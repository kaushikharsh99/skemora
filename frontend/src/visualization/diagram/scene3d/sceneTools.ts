/**
 * Pure geometry, slicing, explode-separation, and metric color-heat lens utilities
 * for the 3D Tensor Atlas (`Scene3DCanvas`).
 */
import * as THREE from 'three'
import type { ArchSpec } from '../../../engine/spec'
import { ATLAS_COLORS, type AtlasBlock } from '../atlas/core'

export type HeatLensMode = 'role' | 'params' | 'kv' | 'compute' | 'dtype'
export type SliceAxis = 'off' | 'x' | 'y' | 'z'

export interface SceneToolState {
  sliceAxis: SliceAxis
  /** Normalized position [0..1] across atlas bounds along `sliceAxis` (0 = full model, 1 = fully clipped). */
  sliceFrac: number
  /** Normalized separation [0..1] spreading layers vertically, heads/ghosts along Z, and motifs radially. */
  explode: number
  heatLens: HeatLensMode
}

export const DEFAULT_TOOL_STATE: SceneToolState = {
  sliceAxis: 'off',
  sliceFrac: 0.5,
  explode: 0,
  heatLens: 'role',
}

export interface HeatLegendSwatch {
  label: string
  color: string
}

export interface HeatBlockColor {
  base: string
  dark: string
  valueLabel: string
  norm: number
}

export const HEAT_LENS_OPTIONS: Array<{ id: HeatLensMode; label: string; title: string }> = [
  { id: 'role', label: 'Role', title: 'Color by tensor role (default)' },
  { id: 'params', label: 'Params', title: 'Heatmap of estimated parameter share' },
  { id: 'kv', label: 'KV Mem', title: 'Heatmap of KV-cache / state memory footprint' },
  { id: 'compute', label: 'Compute', title: 'Heatmap of estimated FLOPs cost' },
  { id: 'dtype', label: 'Dtype', title: 'Color by numeric precision dtype' },
]

// Perceptually ordered cool -> cyan -> amber -> coral ramp (matches observatory tokens).
const HEAT_STOPS_DARK = ['#263a63', '#1f7a9c', '#eab308', '#ef5350']
const HEAT_STOPS_LIGHT = ['#3b5bdb', '#0b7285', '#d97706', '#c92a2a']

const DTYPE_COLORS: Record<string, { base: string; dark: string }> = {
  BF16: { base: '#2b6cb0', dark: '#1a365d' },
  FP16: { base: '#0e7490', dark: '#164e63' },
  F16: { base: '#0e7490', dark: '#164e63' },
  FP32: { base: '#6d28d9', dark: '#3b0764' },
  F32: { base: '#6d28d9', dark: '#3b0764' },
  FP8: { base: '#d97706', dark: '#78350f' },
  F8: { base: '#d97706', dark: '#78350f' },
  INT8: { base: '#c2410c', dark: '#7c2d12' },
  INT4: { base: '#be123c', dark: '#881337' },
  Q4: { base: '#be123c', dark: '#881337' },
}

function sampleRamp(t: number, dark: boolean): { base: string; dark: string } {
  const stops = dark ? HEAT_STOPS_DARK : HEAT_STOPS_LIGHT
  const clamped = Math.max(0, Math.min(1, t))
  const scaled = clamped * (stops.length - 1)
  const i = Math.min(stops.length - 2, Math.floor(scaled))
  const f = scaled - i
  const c0 = new THREE.Color(stops[i])
  const c1 = new THREE.Color(stops[i + 1])
  const base = c0.lerp(c1, f)
  const deep = base.clone().multiplyScalar(dark ? 0.56 : 0.62)
  return { base: `#${base.getHexString()}`, dark: `#${deep.getHexString()}` }
}

function formatCompact(val: number, unit = ''): string {
  if (!Number.isFinite(val) || val <= 0) return `0${unit}`
  if (val >= 1e9) return `${(val / 1e9).toFixed(2)}B${unit}`
  if (val >= 1e6) return `${(val / 1e6).toFixed(2)}M${unit}`
  if (val >= 1e3) return `${(val / 1e3).toFixed(1)}K${unit}`
  return `${Math.round(val)}${unit}`
}

function normalizeDtype(raw?: string): string {
  if (!raw) return 'BF16'
  const u = raw.toUpperCase()
  if (u.includes('FP8') || u.includes('F8') || u.includes('E4M3') || u.includes('E5M2')) return 'FP8'
  if (u.includes('INT4') || u.includes('Q4') || u.includes('NF4')) return 'INT4'
  if (u.includes('INT8') || u.includes('Q8')) return 'INT8'
  if (u.includes('FP32') || u.includes('F32') || u.includes('FLOAT32')) return 'FP32'
  if (u.includes('FP16') || u.includes('F16') || u.includes('FLOAT16')) return 'FP16'
  if (u.includes('BF16') || u.includes('BFLOAT16')) return 'BF16'
  return u
}

export function inferBlockDtype(blk: AtlasBlock, spec: ArchSpec): string {
  const hint = `${blk.meta ?? ''} ${blk.desc}`.toUpperCase()
  if (/\b(?:FP8|F8|E4M3|E5M2)\b/.test(hint)) return 'FP8'
  if (/\b(?:INT4|NF4|Q4_K|AWQ|GPTQ)\b/.test(hint)) return 'INT4'
  if (/\b(?:INT8|Q8)\b/.test(hint)) return 'INT8'
  if (blk.role === 'agg' || /\b(?:NORM|RMSNORM|SOFTMAX|ROUTER|GATE)\b/.test(`${blk.name} ${blk.desc}`.toUpperCase())) {
    return 'FP32'
  }
  const specDtype =
    spec.checkpoint_dtype ??
    (spec.quantization ? `${spec.quantization.method ?? ''} ${spec.quantization.bits ?? ''}` : undefined)
  return normalizeDtype(specDtype)
}

export function computeBlockHeatMetric(blk: AtlasBlock, spec: ArchSpec, mode: HeatLensMode): number {
  const cells = Math.max(1, blk.cx * blk.cy * blk.cz)
  const hidden = Math.max(64, spec.hidden_size || 1024)
  if (mode === 'params') {
    if (blk.role === 'weight') return cells * (blk.condensed ? Math.max(1, spec.num_layers * 0.6) : 1)
    if (blk.role === 'adapter') return cells * 0.65
    if (blk.role === 'agg') return cells * 0.15
    return cells * 0.04
  }
  if (mode === 'kv') {
    const isKv = Boolean(blk.isKvTensor || /\b(k_proj|v_proj|kv_|cache|latent|state|ssm|mem)\b/i.test(`${blk.id} ${blk.name}`))
    if (!isKv) return 0
    const kvRatio =
      spec.attention.num_kv_heads && spec.attention.num_heads
        ? spec.attention.num_kv_heads / Math.max(1, spec.attention.num_heads)
        : 1
    return cells * (blk.condensed ? Math.max(1, spec.num_layers * 0.5) : 1) * (0.35 + 0.65 * kvRatio)
  }
  if (mode === 'compute') {
    const mult =
      blk.role === 'weight'
        ? hidden * 0.08
        : blk.role === 'act'
          ? 12
          : blk.role === 'adapter'
            ? hidden * 0.05
            : 4
    return cells * mult * (blk.condensed ? Math.max(1, spec.num_layers * 0.5) : 1)
  }
  return 0
}

export function computeHeatPalette(
  blocks: AtlasBlock[],
  spec: ArchSpec,
  mode: HeatLensMode,
  dark: boolean,
): { colors: Map<string, HeatBlockColor>; legend: HeatLegendSwatch[] } {
  const colors = new Map<string, HeatBlockColor>()
  if (mode === 'role') {
    for (const blk of blocks) {
      const style = ATLAS_COLORS[blk.role]
      colors.set(blk.id, { base: style.base, dark: style.dark, valueLabel: style.label, norm: 0 })
    }
    return { colors, legend: [] }
  }

  if (mode === 'dtype') {
    const seen = new Set<string>()
    for (const blk of blocks) {
      const dt = inferBlockDtype(blk, spec)
      seen.add(dt)
      const pal = DTYPE_COLORS[dt] ?? { base: '#5e6574', dark: '#374151' }
      colors.set(blk.id, { base: pal.base, dark: pal.dark, valueLabel: dt, norm: 0.5 })
    }
    const legend = Array.from(seen)
      .sort()
      .map(dt => ({ label: dt, color: (DTYPE_COLORS[dt] ?? { base: '#5e6574' }).base }))
    return { colors, legend }
  }

  const raw = new Map<string, number>()
  let maxVal = 0
  for (const blk of blocks) {
    const v = computeBlockHeatMetric(blk, spec, mode)
    raw.set(blk.id, v)
    if (v > maxVal) maxVal = v
  }
  const logMax = Math.log1p(maxVal)
  for (const blk of blocks) {
    const v = raw.get(blk.id) ?? 0
    const norm = logMax > 0 ? Math.log1p(v) / logMax : 0
    const pal = sampleRamp(norm, dark)
    const unit = mode === 'compute' ? ' FLOPs*' : mode === 'kv' ? ' B*' : ' el*'
    colors.set(blk.id, {
      base: pal.base,
      dark: pal.dark,
      valueLabel: v <= 0 ? 'None' : formatCompact(v, unit),
      norm,
    })
  }
  const legend: HeatLegendSwatch[] = [
    { label: 'Low', color: (dark ? HEAT_STOPS_DARK : HEAT_STOPS_LIGHT)[0] },
    { label: 'Mid', color: (dark ? HEAT_STOPS_DARK : HEAT_STOPS_LIGHT)[1] },
    { label: 'High', color: (dark ? HEAT_STOPS_DARK : HEAT_STOPS_LIGHT)[2] },
    { label: 'Peak', color: (dark ? HEAT_STOPS_DARK : HEAT_STOPS_LIGHT)[3] },
  ]
  return { colors, legend }
}

export function computeExplodeOffset(
  blk: AtlasBlock,
  center: THREE.Vector3,
  explode: number,
): { dx: number; dy: number; dz: number } {
  const e = Math.max(0, Math.min(1, explode))
  if (e <= 1e-4) return { dx: 0, dy: 0, dz: 0 }
  const layerFactor = blk.layer != null ? blk.layer * 0.22 : 0
  const headSpread = blk.headIndex != null ? (blk.headIndex - 2) * 3.4 : 0
  const ghostSpread = blk.ghost ? blk.z * 0.65 : 0
  const radialX = (blk.x - center.x) * 0.42
  const verticalY = (blk.y - center.y) * 0.48 + layerFactor
  const depthZ = (blk.z - center.z) * 0.55 + headSpread + ghostSpread
  return { dx: radialX * e, dy: verticalY * e, dz: depthZ * e }
}

/**
 * Returns a clip plane `(nx, ny, nz, d)` where `dot(world, n) + d < 0` is clipped away.
 * At `frac = 0`, nothing is clipped; as `frac` moves toward `1`, the cut sweeps from max to min.
 */
export function computeClipPlane(
  axis: SliceAxis,
  frac: number,
  bounds: THREE.Box3,
): { nx: number; ny: number; nz: number; d: number } | null {
  if (axis === 'off' || bounds.isEmpty()) return null
  const f = Math.max(0, Math.min(1, frac))
  if (axis === 'x') {
    const cut = bounds.max.x - f * (bounds.max.x - bounds.min.x + 2) + 1
    return { nx: -1, ny: 0, nz: 0, d: cut }
  }
  if (axis === 'y') {
    const cut = bounds.max.y - f * (bounds.max.y - bounds.min.y + 2) + 1
    return { nx: 0, ny: -1, nz: 0, d: cut }
  }
  const cut = bounds.max.z - f * (bounds.max.z - bounds.min.z + 2) + 1
  return { nx: 0, ny: 0, nz: -1, d: cut }
}
