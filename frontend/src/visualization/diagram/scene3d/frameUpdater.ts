import * as THREE from 'three'
import { findFlowStageIndexForNode } from '../../../engine/semantic/flowSimulation'
import {
  doesBlockMatchIsolation,
  doesConduitMatchIsolation,
  filterPairsForIsolation,
  frontPoint,
  resolveConcreteKvBlockId,
  resolveFlowAnimator,
  tokenCount,
  type AtlasBlock,
} from '../scene3dModels'
import { blockBox, CAM_DIR, frameGoal } from './cameraRig'
import { ensureDims, ensureHalo } from './sceneBuilder'
import { computeClipPlane, computeExplodeOffset, computeHeatPalette, type HeatBlockColor } from './sceneTools'
import { stepTourClock, type Content, type Engine, type LiveSceneState, type Thread, type TourClockState } from './types'

export interface FrameState {
  tourClock: TourClockState
  lastCascadeIdx: number
  lastCascadeChunk: number
  tmpA: THREE.Vector3
  tmpB: THREE.Vector3
  tmpC: THREE.Vector3
  up: THREE.Vector3
  dir: THREE.Vector3
  tmpBox: THREE.Box3
  winBox: THREE.Box3
  boundsCenter: THREE.Vector3
  clipPlane: THREE.Plane
  clipPlanesArr: THREE.Plane[]
  emptyPlanes: THREE.Plane[]
  heatCacheKey: string
  heatColors: Map<string, HeatBlockColor>
  targetColor: THREE.Color
  targetDark: THREE.Color
}

export function createFrameState(nowMs: number): FrameState {
  const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 10000)
  return {
    tourClock: { lastStageKey: '', stageT0Ms: nowMs, pausedFrac: 0.35, wasPlaying: false },
    lastCascadeIdx: -1,
    lastCascadeChunk: -1,
    tmpA: new THREE.Vector3(),
    tmpB: new THREE.Vector3(),
    tmpC: new THREE.Vector3(),
    up: new THREE.Vector3(0, 1, 0),
    dir: new THREE.Vector3(),
    tmpBox: new THREE.Box3(),
    winBox: new THREE.Box3(),
    boundsCenter: new THREE.Vector3(),
    clipPlane,
    clipPlanesArr: [clipPlane],
    emptyPlanes: [],
    heatCacheKey: '',
    heatColors: new Map(),
    targetColor: new THREE.Color(),
    targetDark: new THREE.Color(),
  }
}

function streamMatchesFilter(blk: AtlasBlock, filter: 'all' | 'vision' | 'projector' | 'text'): boolean {
  if (filter === 'all') return true
  if (filter === 'projector') return blk.stream === 'proj'
  return blk.stream === filter
}

function setThread(fs: FrameState, th: Thread, a: THREE.Vector3, b: THREE.Vector3, phase: number): void {
  fs.dir.subVectors(b, a)
  const len = fs.dir.length()
  if (len < 0.05) {
    th.line.visible = false
    for (const d of th.dots) d.visible = false
    return
  }
  th.line.visible = true
  th.line.position.copy(a).addScaledVector(fs.dir, 0.5)
  th.line.scale.set(1, len, 1)
  th.line.quaternion.setFromUnitVectors(fs.up, fs.dir.normalize())
  th.dots.forEach((d, k) => {
    d.visible = true
    d.position.copy(a).lerp(b, (phase + k / th.dots.length) % 1)
  })
}

export function updateSceneFrame(
  eng: Engine,
  c: Content,
  L: LiveSceneState,
  fs: FrameState,
  now: number,
  dt: number,
  captionEl: HTMLDivElement | null,
  readoutEl: HTMLDivElement | null,
): void {
  const { camera, controls } = eng
  const { tmpA, tmpB, tmpC, tmpBox, winBox } = fs
  const isTour = L.mode === 'tour'
  const exploreStageIdx =
    !isTour && L.selectedNodeId ? findFlowStageIndexForNode(L.flowTimeline, L.selectedNodeId) : -1
  const exploreStage = exploreStageIdx >= 0 ? L.flowTimeline[exploreStageIdx] : null
  const stage = isTour ? L.activeStage : exploreStage
  const stageKey = isTour && stage ? `${stage.id}:${L.stageIdx}` : ''
  const speed = Math.max(0.25, L.playbackSpeed || 1)
  const dwell = Math.max(0.5, stage?.dwell ?? 1)
  const playDur = (2.35 * dwell) / speed
  const flow = stage ? c.atlas.flows.get(stage.id) : undefined
  const animator = flow ? resolveFlowAnimator(flow, L.spec) : null
  const filterActive = !isTour && L.stageFilter !== 'all'
  const spotlight =
    (Boolean(flow) && (isTour ? L.stageIdx > 0 || L.isPlaying || Boolean(L.selectedNodeId) : Boolean(L.selectedNodeId))) ||
    filterActive ||
    L.isolation.active

  let s = 0
  if (isTour) {
    const clockStep = stepTourClock(fs.tourClock, stageKey, L.isPlaying, now, playDur)
    s = clockStep.s
    if (clockStep.stepChanged) {
      fs.lastCascadeIdx = -1
      fs.lastCascadeChunk = -1
    }
  }

  const isSeq = Boolean(isTour && animator?.isSequential && flow && flow.pairs.length > 0)
  const nPairs = flow?.pairs.length ?? 0
  let cIdx = -1
  let cS = s
  if (isSeq && flow) {
    const targetIdx = Math.min(nPairs - 1, Math.floor(s * nPairs))
    if (L.isPlaying && fs.lastCascadeIdx >= 0 && targetIdx > fs.lastCascadeIdx + 1) {
      cIdx = fs.lastCascadeIdx + 1
      cS = 0.85
    } else {
      cIdx = targetIdx
      cS = Math.min(0.9999, s * nPairs - cIdx)
    }
    fs.lastCascadeIdx = cIdx
    if (L.followCamera && nPairs > 6 && now >= eng.userOverrideUntil) {
      const chunk = Math.floor(cIdx / 3)
      if (chunk !== fs.lastCascadeChunk) {
        fs.lastCascadeChunk = chunk
        winBox.makeEmpty()
        const winLo = Math.max(0, chunk * 3 - 1)
        const winHi = Math.min(nPairs - 1, chunk * 3 + 4)
        for (let i = winLo; i <= winHi; i++) {
          const pair = flow.pairs[i]
          const dBlk = c.atlas.blockById.get(pair.dst)
          const aBlk = pair.b ? c.atlas.blockById.get(pair.b) : undefined
          const mBlk = pair.b ? c.atlas.blockById.get(pair.b.replace(/_attn$/, '_mlp')) : undefined
          for (const kb of [dBlk, aBlk, mBlk]) if (kb) winBox.union(blockBox(kb, tmpBox))
        }
        if (!winBox.isEmpty()) eng.goal = frameGoal(eng, winBox, 1.16, CAM_DIR)
      }
    }
  }
  const rawActivePairs = isSeq && flow ? [flow.pairs[cIdx]] : (flow?.pairs ?? [])
  const iso = L.isolation
  const activePairs = iso.active ? filterPairsForIsolation(rawActivePairs, iso, c.atlas.blockById) : rawActivePairs

  const dst = new Set<string>()
  const src = new Set<string>()
  const focus = new Set<string>(flow?.focus ?? [])
  for (const p of activePairs) {
    dst.add(p.dst)
    if (p.a) src.add(p.a)
    if (p.b) src.add(p.b)
  }

  const dimsBudget = new Set<string>()
  for (const p of activePairs) {
    if (dimsBudget.size >= 3) break
    const d = c.blocks.get(p.dst)
    const allowZ = iso.active ? doesBlockMatchIsolation(d?.blk ?? c.atlas.blocks[0], iso) : Boolean(d && d.blk.z > -0.5)
    if (d && allowZ) {
      dimsBudget.add(p.dst)
      if (p.b) {
        const bb = c.blocks.get(p.b)
        if (bb && bb.blk.role === 'weight' && (iso.active ? doesBlockMatchIsolation(bb.blk, iso) : bb.blk.z > -0.5)) {
          dimsBudget.add(p.b)
        }
      }
    }
  }

  const k = 1 - Math.exp(-dt * 7)
  const clipSpec = computeClipPlane(L.tools.sliceAxis, L.tools.sliceFrac, c.atlas.bounds)
  const clipping = clipSpec !== null
  if (clipSpec) {
    fs.clipPlane.normal.set(clipSpec.nx, clipSpec.ny, clipSpec.nz)
    fs.clipPlane.constant = clipSpec.d
  }
  c.atlas.bounds.getCenter(fs.boundsCenter)
  const heatKey = `${L.spec.name}:${L.tools.heatLens}:${L.themeDark ? 'd' : 'l'}:${c.atlas.blocks.length}`
  if (heatKey !== fs.heatCacheKey) {
    fs.heatCacheKey = heatKey
    fs.heatColors = computeHeatPalette(c.atlas.blocks, L.spec, L.tools.heatLens, L.themeDark).colors
  }

  for (const rt of c.blocks.values()) {
    const id = rt.blk.id
    const off = computeExplodeOffset(rt.blk, fs.boundsCenter, L.tools.explode)
    const mx = rt.basePos.x + off.dx
    const my = rt.basePos.y + off.dy
    const mz = rt.basePos.z + off.dz
    rt.mesh.position.set(mx, my, mz)
    if (rt.halo) rt.halo.position.set(mx, my, mz)
    if (rt.dims) rt.dims.position.set(off.dx, off.dy, off.dz)
    const isKbFocused = L.kbFocusBlockId === id
    const inIsoScope = Boolean(iso.active && rt.blk.headPrefix === iso.scopePrefix && rt.blk.headIndex != null)
    const matchesIso = !inIsoScope || doesBlockMatchIsolation(rt.blk, iso)
    const isIsolatedHeadSlice = Boolean(inIsoScope && iso.selectedHead != null && rt.blk.headIndex === iso.selectedHead)
    const hlT =
      dst.has(id) || isKbFocused
        ? 1
        : src.has(id)
          ? 0.55
          : inIsoScope && matchesIso
            ? isIsolatedHeadSlice ? 0.55 : 0.42
            : focus.has(id) && matchesIso
              ? 0.3
              : 0
    const inFocus = inIsoScope
      ? matchesIso
      : flow
        ? focus.has(id)
        : streamMatchesFilter(rt.blk, L.stageFilter)
    const dimT = spotlight && !inFocus && !isKbFocused ? (inIsoScope ? 0.72 : rt.blk.condensed ? 0.5 : isTour ? 0.62 : 0.48) : 0
    rt.hl += (hlT - rt.hl) * k
    rt.dim += (dimT - rt.dim) * k
    if (rt.mat) {
      const u = rt.mat.uniforms
      const fade = rt.dim > 0.03
      if (rt.mat.transparent !== fade) {
        rt.mat.transparent = fade
        rt.mat.depthWrite = !fade
      }
      const wantSide = clipping ? THREE.DoubleSide : THREE.FrontSide
      if (rt.mat.side !== wantSide) rt.mat.side = wantSide
      u.uClipEnabled.value = clipping ? 1 : 0
      if (clipSpec) {
        ;(u.uClipPlane.value as THREE.Vector4).set(clipSpec.nx, clipSpec.ny, clipSpec.nz, clipSpec.d)
      }
      const hc = fs.heatColors.get(id)
      if (hc) {
        fs.targetColor.set(hc.base)
        fs.targetDark.set(hc.dark)
        ;(u.uColor.value as THREE.Color).lerp(fs.targetColor, k)
        ;(u.uDark.value as THREE.Color).lerp(fs.targetDark, k)
      }
      u.uOpacity.value = 1 - rt.dim * 0.95
      u.uHighlight.value = rt.hl
      u.uDim.value = rt.dim * 0.55
      u.uGhost.value = rt.blk.ghost && !(inIsoScope && matchesIso) ? 1 : 0
      u.uFill.value = -1
      ;(u.uBandA.value as THREE.Vector4).set(0, 0, 0, 0)
      ;(u.uBandB.value as THREE.Vector4).set(0, 0, 0, 0)
      ;(u.uFocusCell.value as THREE.Vector3).set(0, 0, 0)
    }
    const wantPlanes = clipping ? fs.clipPlanesArr : fs.emptyPlanes
    for (const bm of rt.basic) {
      bm.opacity = 1 - rt.dim * 0.8
      if (bm.clippingPlanes !== wantPlanes) bm.clippingPlanes = wantPlanes
    }
    if (rt.labelMat) rt.labelMat.opacity = 1 - rt.dim * 0.85
    if (rt.halo) {
      const hm = rt.halo.material as THREE.MeshBasicMaterial
      const activeHalo = dst.has(id) || isKbFocused
      const targetHalo = activeHalo ? (isTour && !L.isPlaying ? 0.24 : 0.2 + 0.08 * Math.sin(now / 260)) : 0
      hm.opacity = activeHalo ? targetHalo : Math.max(0, hm.opacity - dt)
      rt.halo.visible = hm.opacity > 0.01
    } else if (dst.has(id) || isKbFocused) {
      ensureHalo(c, rt)
    }
    const showDims =
      (L.preset >= 2 && (dimsBudget.has(id) || eng.hover?.id === id || isKbFocused)) ||
      (!isTour && L.preset >= 3 && (iso.active ? inIsoScope && matchesIso : focus.has(id) && rt.blk.z > -0.5))
    if (showDims) {
      const d = ensureDims(c, rt)
      if (d) d.position.set(off.dx, off.dy, off.dz)
    }
    if (rt.dims) rt.dims.visible = showDims
    if (rt.label) {
      rt.label.position.set(mx, rt.labelBaseY + off.dy + (showDims && rt.blk.dimX ? 1.6 : 0), mz + rt.blk.dz / 2 + 0.05)
    }
  }

  for (const th of c.threads) th.on = false
  let threadIdx = 0
  const addThread = (a: THREE.Vector3, b: THREE.Vector3, phase: number) => {
    const th = c.threads[threadIdx]
    if (!th) return
    threadIdx += 1
    th.on = true
    setThread(fs, th, a, b, phase)
  }

  let readout = ''
  const colName = (blk: AtlasBlock, i: number) => {
    if (blk.stream === 'text') {
      const lbl = c.atlas.columnLabels[i]
      if (lbl != null) return `"${lbl.trim() || lbl}"`
    }
    return `#${i}`
  }
  if (isTour && flow && animator) {
    const res = animator.animate({
      flow,
      progress: s,
      subProgress: cS,
      activeIndex: cIdx,
      completedPairs: isSeq && cIdx > 0 ? flow.pairs.slice(0, cIdx) : [],
      activePairs,
      tokenLabel: colName,
      columnTokenIds: c.atlas.columnTokenIds,
      block: id => (id ? c.handles.get(id) : undefined),
      addThread,
      tmpA,
      tmpB,
      tmpC,
    })
    readout = res.readout
    if (iso.active && readout && !/^Head \d+/i.test(readout)) {
      const isoTag = iso.selectedHead != null ? `Head ${iso.selectedHead}` : `KV Group ${iso.activeGroup}`
      readout = `${isoTag} · ${readout}`
    }
  }

  if (eng.hover && (!flow || flow.kind === 'focus' || !dst.has(eng.hover.id))) {
    const rt = c.blocks.get(eng.hover.id)
    if (rt?.mat) {
      ;(rt.mat.uniforms.uFocusCell.value as THREE.Vector3).set(eng.hover.u, eng.hover.v, 1)
      frontPoint(rt.blk, eng.hover.u, eng.hover.v, tmpB)
      for (const f of c.atlas.flows.values()) {
        const pair = f.pairs.find(pp => pp.dst === rt.blk.id && pp.a !== rt.blk.id)
        if (!pair || f.kind === 'focus') continue
        const Tn = tokenCount(rt.blk)
        const tIdx = rt.blk.tokenAxis === 'y' ? Math.floor(eng.hover.v * Tn) : Math.floor(eng.hover.u * Tn)
        const featPos = rt.blk.tokenAxis === 'y' ? eng.hover.u : eng.hover.v
        const resolvedAId = pair.a ? (resolveConcreteKvBlockId(c.atlas.blockById.get(pair.a), c.atlas.blockById) ?? pair.a) : undefined
        const resolvedBId = pair.b ? (resolveConcreteKvBlockId(c.atlas.blockById.get(pair.b), c.atlas.blockById) ?? pair.b) : undefined
        const A = resolvedAId ? c.blocks.get(resolvedAId) : undefined
        let B = resolvedBId ? c.blocks.get(resolvedBId) : undefined

        if (A && A.blk.id.endsWith('_scores') && !B) {
          const scorePair = f.pairs.find(pp => pp.dst === A.blk.id && pp.b)
          if (scorePair) {
            const kId = scorePair.b ? (resolveConcreteKvBlockId(c.atlas.blockById.get(scorePair.b), c.atlas.blockById) ?? scorePair.b) : undefined
            const qBlk = scorePair.a ? c.blocks.get(scorePair.a) : undefined
            const kBlk = kId ? c.blocks.get(kId) : undefined
            if (qBlk?.mat && qBlk.blk.tokenAxis) {
              const nQ = tokenCount(qBlk.blk)
              const posQ = (Math.min(nQ - 1, tIdx) + 0.5) / nQ
              ;(qBlk.mat.uniforms.uBandA.value as THREE.Vector4).set(qBlk.blk.tokenAxis === 'x' ? 0 : 1, posQ, 0, 1)
            }
            if (kBlk) B = kBlk
          }
        }

        if (A?.mat && A.blk.tokenAxis) {
          const n = tokenCount(A.blk)
          const pos = (Math.min(n - 1, tIdx) + 0.5) / n
          ;(A.mat.uniforms.uBandA.value as THREE.Vector4).set(A.blk.tokenAxis === 'x' ? 0 : 1, pos, 0, 1)
          const pa = A.blk.tokenAxis === 'x' ? frontPoint(A.blk, pos, 0.5, tmpA) : frontPoint(A.blk, 0.5, pos, tmpA)
          addThread(pa, tmpB, (now / 900) % 1)
        }
        if (B?.mat) {
          if (f.kind === 'attn') {
            if (B.blk.tokenAxis) {
              const nB = tokenCount(B.blk)
              const kIdx = Math.min(nB - 1, Math.floor(featPos * nB))
              const kPos = (kIdx + 0.5) / nB
              ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(B.blk.tokenAxis === 'x' ? 0 : 1, kPos, 0, 1)
              const pb = B.blk.tokenAxis === 'x' ? frontPoint(B.blk, kPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, kPos, tmpC)
              addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
            }
          } else if (f.kind === 'context') {
            const featAxis: 0 | 1 = B.blk.tokenAxis === 'y' ? 0 : 1
            ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(featAxis, featPos, 0, 1)
            const pb = featAxis === 0 ? frontPoint(B.blk, featPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, featPos, tmpC)
            addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
          } else if (f.kind === 'matmul') {
            const axis: 0 | 1 = rt.blk.tokenAxis === 'y' ? 0 : 1
            ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(axis, featPos, 0, 1)
            const pb = axis === 0 ? frontPoint(B.blk, featPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, featPos, tmpC)
            addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
          } else if (f.kind === 'lookup' || f.kind === 'add') {
            const bAxis: 0 | 1 = B.blk.tokenAxis === 'y' ? 1 : 0
            const nB = B.blk.tokenAxis ? tokenCount(B.blk) : 1
            const bPos = (Math.min(nB - 1, tIdx) + 0.5) / nB
            ;(B.mat.uniforms.uBandB.value as THREE.Vector4).set(bAxis, bPos, 0, 1)
            const pb = bAxis === 0 ? frontPoint(B.blk, bPos, 0.5, tmpC) : frontPoint(B.blk, 0.5, bPos, tmpC)
            addThread(pb, tmpB, ((now / 900) + 0.5) % 1)
          }
        }
        break
      }
    }
  }
  for (const th of c.threads) {
    if (!th.on) {
      th.line.visible = false
      for (const d of th.dots) d.visible = false
    }
  }

  if (readoutEl && readoutEl.textContent !== readout) {
    readoutEl.textContent = readout
    readoutEl.style.display = readout ? 'block' : 'none'
  }
  if (captionEl) {
    const activeCaptionStage = isTour ? stage : null
    const anchorId = isTour ? (flow?.pairs[0]?.dst ?? flow?.focus[0]) : undefined
    const anchor = anchorId && spotlight ? c.atlas.blockById.get(anchorId) : undefined
    if (anchor && activeCaptionStage) {
      tmpA.set(anchor.x, anchor.y + anchor.dy / 2 + (anchor.dimX ? 2.2 : 1.0), anchor.z + anchor.dz / 2).project(camera)
      const capW = captionEl.offsetWidth || 260
      const capH = captionEl.offsetHeight || 60
      const minX = eng.panelPx + 12
      let sx = (tmpA.x * 0.5 + 0.5) * eng.width - capW / 2
      let sy = (-tmpA.y * 0.5 + 0.5) * eng.height - capH - 14
      sx = Math.max(minX, Math.min(eng.width - capW - 12, sx))
      sy = Math.max(10, Math.min(eng.height - capH - 10, sy))
      captionEl.style.transform = `translate3d(${Math.round(sx)}px, ${Math.round(sy)}px, 0)`
      captionEl.style.opacity = tmpA.z < 1 ? '1' : '0'
    } else {
      captionEl.style.opacity = '0'
    }
  }

  if (c.tileCursor) {
    const tiles = c.atlas.blockById.get('tokens_row')
    const cm = c.tileCursor.material as THREE.MeshBasicMaterial
    const active = Boolean(stage && (stage.id === 'tokenizer' || stage.id === 'embed_tokens' || stage.id === 'input_tokens'))
    if (tiles && active) {
      const n = Math.max(1, tiles.cx)
      const spans = tiles.tileSpans ?? Array.from({ length: n }, () => 1)
      const totalCols = Math.max(1, spans.reduce((a, v) => a + v, 0))
      const colNow = Math.floor(s * totalCols)
      let acc = 0
      let t = 0
      for (let i = 0; i < n; i++) {
        acc += spans[i] ?? 1
        if (colNow < acc) {
          t = i
          break
        }
      }
      c.tileCursor.position.x = tiles.x - tiles.dx / 2 + (t + 0.5) * (tiles.dx / n)
      cm.opacity = 0.35
    } else cm.opacity = 0
    c.tileCursor.visible = cm.opacity > 0
  }

  const pulse = isTour && !L.isPlaying ? 0.5 : 0.5 + 0.5 * Math.sin(now / 220)
  for (const ar of c.arrows) {
    const on = Boolean(stage && ar.a.stages.includes(stage.id))
    const wave = Math.max(0, Math.sin(now / 650 + ar.a.from[1] / 26))
    const target = on ? 0.7 + 0.25 * pulse : spotlight ? 0.12 : isTour ? 0.4 : 0.28 + 0.5 * wave * wave
    ar.op += (target - ar.op) * k
    ar.mat.opacity = ar.op
  }
  for (const sm of c.streams) {
    const on = Boolean(stage && sm.s.stages.includes(stage.id))
    const swave = Math.max(0, Math.sin(now / 650 + sm.s.top / 26))
    const target = on ? 0.45 + 0.2 * pulse : spotlight ? 0.12 : isTour ? 0.24 : 0.2 + 0.25 * swave
    sm.op += (target - sm.op) * k
    sm.mat.opacity = sm.op
  }
  for (const cd of c.conduits) {
    const stageOn = !stage || cd.c.stages.includes(stage.id)
    const matchesIso = !iso.active || doesConduitMatchIsolation(cd.c, iso)
    const target =
      iso.active && matchesIso
        ? stageOn ? 0.85 : 0.5
        : iso.active && !matchesIso
          ? 0.06
          : stageOn && stage
            ? 0.55 + 0.2 * pulse
            : spotlight ? 0.14 : 0.34
    cd.op += (target - cd.op) * k
    cd.mat.opacity = cd.op
  }

  const pxPerWorld = eng.height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2))
  for (const tx of c.texts) {
    const dist = camera.position.distanceTo(tx.mesh.position)
    const px = (tx.t.size * pxPerWorld) / Math.max(1, dist)
    const on = !tx.t.stages || !stage || tx.t.stages.includes(stage.id)
    let isoTextFade = 1
    if (iso.active && iso.scopePrefix && L.activeHeadScope && tx.t.id.startsWith(iso.scopePrefix)) {
      const tagMatch = /h(\d+)_tag$/.exec(tx.t.id)
      if (tagMatch) {
        const logicalH = L.activeHeadScope.windowStart + Number(tagMatch[1])
        const matchesTag =
          iso.selectedHead != null
            ? logicalH === iso.selectedHead
            : Math.floor(logicalH / Math.max(1, L.activeHeadScope.groupSize)) === iso.activeGroup
        isoTextFade = matchesTag ? 1 : 0.16
      }
    }
    tx.mesh.visible = px > 5
    tx.mat.opacity = Math.min(1, (px - 5) / 6) * (spotlight && !on ? 0.35 : 1) * isoTextFade
  }

  const placed: Array<[number, number]> = []
  const ordered = [...c.sections].sort((a, b) => b.h - a.h)
  for (const sec of ordered) {
    const dist = camera.position.distanceTo(sec.label.position)
    const headerPx = (1.9 * pxPerWorld) / Math.max(1, camera.position.distanceTo(controls.target))
    const zoomedOut = Math.min(1, Math.max(0, (12 - headerPx) / 3))
    const sectionClipped = Boolean(clipSpec && fs.clipPlane.distanceToPoint(sec.label.position) < -0.5)
    const op = zoomedOut * (spotlight ? 0.55 : 1) * (sectionClipped ? 0.22 : 1)
    sec.lineMat.opacity = (0.1 + 0.7 * zoomedOut) * (sectionClipped ? 0.22 : 1)
    for (const mm of sec.mats) mm.opacity = op
    tmpA.copy(sec.label.position).project(camera)
    const inFront = tmpA.z > -1 && tmpA.z < 1
    const sx = tmpA.x * eng.width * 0.5
    const sy = tmpA.y * eng.height * 0.5
    const clash = placed.some(([px, py]) => Math.abs(px - sx) < 240 && Math.abs(py - sy) < 38)
    const actionW = Math.min(260, Math.max(160, eng.width * 0.34))
    const underAction = !isTour && sy > eng.height / 2 - 84 && sx > eng.width / 2 - actionW
    sec.label.visible = inFront && op > 0.02 && !clash && !underAction
    if (sec.label.visible) placed.push([sx, sy])
    sec.label.quaternion.copy(camera.quaternion)
    sec.label.scale.setScalar((Math.min(21, Math.max(15, eng.width / 44)) * dist) / pxPerWorld)
  }
  for (const rt of c.blocks.values()) {
    if (!rt.label) continue
    if (clipSpec && fs.clipPlane.distanceToPoint(rt.mesh.position) < -0.5) {
      rt.label.visible = false
      continue
    }
    const dist = camera.position.distanceTo(rt.label.position)
    const px = ((rt.blk.label?.size ?? 1) * pxPerWorld) / Math.max(1, dist)
    rt.label.visible = px > 6.5
    if (rt.labelMat) rt.labelMat.opacity = Math.min(1, (px - 6.5) / 5) * (1 - rt.dim * 0.85)
  }
}
