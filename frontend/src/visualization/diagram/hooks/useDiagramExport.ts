import { useCallback, useEffect, useRef, useState } from 'react'
import {
  downloadArchitectureDiagram,
  sanitizeExportFilename,
  svgToPngBlob,
  triggerDownload,
} from '../../../shared/api/api'
import {
  buildEmbedIframeSnippet,
  buildEmbedMarkdownSnippet,
  exportArchBundleJson,
  exportLayoutToDot,
  exportLayoutToMermaid,
  exportTensorBomCsv,
  generatePyTorchSkeleton,
} from '../../../engine/export'
import type { ArchSpec } from '../../../shared/model-metadata/types'
import type { TensorInfo } from '../../../graph/types'
import { renderSemanticDiagram } from '../../../engine/semantic/render'
import type { DetailPreset, DiagramLayout, WorkspaceState } from '../../../engine/semantic/types'
import { DEFAULT_CAMERA } from '../diagramHelpers'

export type StructuredExportKind = 'mermaid' | 'dot' | 'csv' | 'json' | 'pytorch' | 'glb' | 'webm' | 'embed'

export interface UseDiagramExportArgs {
  model: string
  spec: ArchSpec | null
  tensors: TensorInfo[]
  layout: DiagramLayout | null
  workspaceState: WorkspaceState
  spatial: boolean
  preset: DetailPreset
  showShareToast: (message: string, isError: boolean, durationMs?: number) => void
}

export function useDiagramExport({
  model,
  spec,
  tensors,
  layout,
  workspaceState,
  spatial,
  preset,
  showShareToast,
}: UseDiagramExportArgs) {
  const [showExportMenu, setShowExportMenu] = useState(false)
  const exportRef = useRef<HTMLDivElement>(null)
  const capture3dPngRef = useRef<(() => Promise<Blob | null>) | null>(null)
  const export3dGlbRef = useRef<(() => Promise<Blob | null>) | null>(null)
  const record3dWebMRef = useRef<((durationMs?: number) => Promise<Blob | null>) | null>(null)

  const handleRegisterCapturePng = useCallback((fn: (() => Promise<Blob | null>) | null) => {
    capture3dPngRef.current = fn
  }, [])
  const handleRegisterExportGlb = useCallback((fn: (() => Promise<Blob | null>) | null) => {
    export3dGlbRef.current = fn
  }, [])
  const handleRegisterRecordWebM = useCallback((fn: ((durationMs?: number) => Promise<Blob | null>) | null) => {
    record3dWebMRef.current = fn
  }, [])

  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setShowExportMenu(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowExportMenu(false)
      }
    }
    document.addEventListener('mousedown', onMouseDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onMouseDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [])

  const handleExportStructured = async (kind: StructuredExportKind) => {
    setShowExportMenu(false)
    if (!spec) return
    const safeName = sanitizeExportFilename(model)
    try {
      if (kind === 'mermaid' && layout) {
        triggerDownload(exportLayoutToMermaid(layout, spec), `${safeName}.mmd`)
        return
      }
      if (kind === 'dot' && layout) {
        triggerDownload(exportLayoutToDot(layout, spec), `${safeName}.dot`)
        return
      }
      if (kind === 'csv') {
        triggerDownload(exportTensorBomCsv(tensors), `${safeName}-tensors.csv`)
        return
      }
      if (kind === 'json') {
        triggerDownload(exportArchBundleJson(model, spec, tensors), `${safeName}-bundle.json`)
        return
      }
      if (kind === 'pytorch') {
        triggerDownload(generatePyTorchSkeleton(spec), `${safeName}.py`)
        return
      }
      if (kind === 'glb' && export3dGlbRef.current) {
        const blob = await export3dGlbRef.current()
        if (blob) triggerDownload(blob, `${safeName}.glb`)
        return
      }
      if (kind === 'webm' && record3dWebMRef.current) {
        showShareToast('Recording 3s 3D clip…', false, 3200)
        const blob = await record3dWebMRef.current(3000)
        if (blob) triggerDownload(blob, `${safeName}-3d.webm`)
        else showShareToast('WebM recording is unsupported in this browser.', true, 3000)
        return
      }
      if (kind === 'embed') {
        const origin = typeof window !== 'undefined' ? window.location.origin : 'https://skemora.vercel.app'
        const iframe = buildEmbedIframeSnippet(origin, model, { view: spatial ? '3d' : '2d', preset })
        const md = buildEmbedMarkdownSnippet(origin, model)
        await navigator.clipboard?.writeText?.(`${iframe}\n\n${md}`)
        showShareToast('Copied iframe & Markdown embed snippets.', false, 2800)
      }
    } catch {
      showShareToast('Export failed — please retry.', true, 3000)
    }
  }

  const handleExportWorkspace = async (format: 'svg' | 'png') => {
    setShowExportMenu(false)
    if (!layout || !spec) return
    const safeName = sanitizeExportFilename(model)
    const suffix = spatial ? 'schematic-2d' : 'workspace'
    try {
      if (format === 'svg') {
        const exportSvg = renderSemanticDiagram(layout, spec, workspaceState, {
          interactive: false,
        })
        triggerDownload(exportSvg, `${safeName}-${suffix}.svg`)
        return
      }
      if (spatial && capture3dPngRef.current) {
        const liveBlob = await capture3dPngRef.current()
        if (liveBlob) {
          triggerDownload(liveBlob, `${safeName}-live-3d.png`)
          return
        }
      }
      const exportSvg = renderSemanticDiagram(layout, spec, workspaceState, {
        interactive: false,
        camera: spatial ? DEFAULT_CAMERA : undefined,
      })
      const blob = await svgToPngBlob(exportSvg, 2)
      triggerDownload(blob, `${safeName}-${suffix}.png`)
    } catch {
      showShareToast('Export failed on this browser — try SVG vector export.', true, 3000)
    }
  }

  const handlePresetDownload = async (mode: 'preset1' | 'preset2' | 'preset3', format: 'svg' | 'png') => {
    setShowExportMenu(false)
    try {
      await downloadArchitectureDiagram(model, mode, format, workspaceState)
    } catch {
      showShareToast('Export failed — please retry or use SVG export.', true, 3000)
    }
  }

  return {
    showExportMenu,
    setShowExportMenu,
    exportRef,
    handleRegisterCapturePng,
    handleRegisterExportGlb,
    handleRegisterRecordWebM,
    handleExportStructured,
    handleExportWorkspace,
    handlePresetDownload,
  }
}
