import type { ArchSpec } from '../../shared/model-metadata/types'
import { isLayerMoe } from '../../engine/spec'
import { type DiagramCamera } from '../../engine/semantic/tensorScene'
import type { DetailPreset, SemanticNode } from '../../engine/semantic/types'

export const DEFAULT_CAMERA: DiagramCamera = { yaw: -32, pitch: -23 }

export const DETAIL_MODE_META: Record<DetailPreset, { label: string; summary: string }> = {
  1: {
    label: '1 · Overview',
    summary: 'Macro blocks, residual stream & parameter share',
  },
  2: {
    label: '2 · Modules',
    summary: 'Projections (Q/K/V/O, GQA/MLA), MoE & Vision mergers',
  },
  3: {
    label: '3 · Deep',
    summary: 'Atomic tensor math, masks, norms & exact shapes',
  },
}

export interface SearchTreeEntry {
  node: SemanticNode
  ancestors: string[]
}

export interface CompareModelSuggestion {
  id: string
  author?: string
  pipeline_tag?: string
  downloads?: number
}

export function cleanCompareModelId(raw: string): string | null {
  let s = raw.trim()
  if (!s) return null

  if (/^https?:\/\//i.test(s)) {
    try {
      const url = new URL(s)
      if (!/^(?:www\.)?huggingface\.co$/i.test(url.hostname)) return null
      s = url.pathname
    } catch {
      return null
    }
  } else {
    s = s.replace(/^(?:www\.)?huggingface\.co\//i, '')
  }

  s = s.split(/[?#]/, 1)[0]
  s = s.replace(/^\/+/, '')
  s = s.replace(/\/(?:tree|blob|resolve)\/[^/]+(?:\/.*)?$/i, '')
  s = s.replace(/\/+$/, '')
  const parts = s.split('/')
  if (parts.length !== 2 || parts.some(part => !part || /\s/.test(part))) return null
  return `${parts[0]}/${parts[1]}`
}

export function formatPatchSize(v: ArchSpec['vision']): string {
  if (v?.patch_size == null) return '—'
  return v.patch_width != null ? `${v.patch_size}×${v.patch_width}px` : `${v.patch_size}px`
}

export function formatModalityLabel(modality?: ArchSpec['modality']): string {
  if (modality === 'vision') return 'Vision Encoder'
  if (modality === 'vlm') return 'Vision-Language (VLM)'
  if (modality === 'encoder_only') return 'Encoder-Only'
  if (modality === 'encoder_decoder') return 'Encoder-Decoder'
  if (modality === 'structural') return 'Structural Architecture'
  return 'LLM'
}

export function formatImageSize(sz: number | [number, number] | null | undefined): string {
  if (sz == null) return 'Dynamic'
  if (Array.isArray(sz)) return `${sz[0]} × ${sz[1]}`
  return `${sz} × ${sz}`
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return '—'
  if (bytes === 0) return '0 B (no KV cache)'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`
  return `${bytes.toLocaleString()} B`
}

export function collectSemanticTreeEntries(
  node: SemanticNode,
  ancestors: string[] = [],
  out: SearchTreeEntry[] = []
): SearchTreeEntry[] {
  if (node.kind !== 'model') {
    out.push({ node, ancestors })
  }
  const nextAncestors = node.is_expandable ? [...ancestors, node.id] : ancestors
  if (node.children) {
    for (const child of node.children) {
      collectSemanticTreeEntries(child, nextAncestors, out)
    }
  }
  return out
}

export function treeContainsId(node: SemanticNode | null, targetId: string): boolean {
  if (!node) return false
  if (node.id === targetId) return true
  if (node.children) {
    for (const c of node.children) {
      if (treeContainsId(c, targetId)) return true
    }
  }
  return false
}

export function remapLayerNodeId(
  nodeId: string,
  oldLayer: number,
  newLayer: number,
  spec: ArchSpec
): string {
  const prefix = `layer_${oldLayer}_`
  if (!nodeId.startsWith(prefix)) return nodeId
  let suffix = nodeId.slice(prefix.length)
  const wasMoe = isLayerMoe(spec, oldLayer)
  const isNowMoe = isLayerMoe(spec, newLayer)
  if (wasMoe && !isNowMoe && suffix === 'moe') suffix = 'ffn'
  else if (!wasMoe && isNowMoe && suffix === 'ffn') suffix = 'moe'
  return `layer_${newLayer}_${suffix}`
}

export function remapVisionLayerNodeId(
  nodeId: string,
  oldVLayer: number,
  newVLayer: number
): string {
  const prefix = `vision_layer_${oldVLayer}_`
  if (!nodeId.startsWith(prefix)) return nodeId
  return `vision_layer_${newVLayer}_${nodeId.slice(prefix.length)}`
}
