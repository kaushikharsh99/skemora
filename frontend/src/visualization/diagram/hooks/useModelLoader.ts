import { useEffect, useState } from 'react'
import {
  fetchCompiledScene,
  fetchModelInventory,
  getCachedCompiledScene,
} from '../../../shared/api/api'
import type { CompiledModelScene } from '../../../modular'
import type { ArchSpec } from '../../../shared/model-metadata/types'
import { verifySpecAgainstTensors } from '../../../engine/spec'
import { annotate } from '../../../graph/mapping'
import type { MetadataCoverage, TensorInfo } from '../../../graph/types'
import type { InventoryResult } from '../../../graph/tensors'

export interface ModelLoaderState {
  compiledScene: CompiledModelScene | null
  spec: ArchSpec | null
  tensors: TensorInfo[]
  inventoryCoverage: MetadataCoverage | null
  inventoryNote: string | null
  err: string
  loading: boolean
}

export function useModelLoader(
  model: string,
  selectedLayer: number,
  selectedVisionLayer: number,
  onResetFitKey: () => void,
): ModelLoaderState {
  const [compiledScene, setCompiledScene] = useState<CompiledModelScene | null>(null)
  const [spec, setSpec] = useState<ArchSpec | null>(null)
  const [tensors, setTensors] = useState<TensorInfo[]>([])
  const [inventoryCoverage, setInventoryCoverage] = useState<MetadataCoverage | null>(null)
  const [inventoryNote, setInventoryNote] = useState<string | null>(null)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(true)

  // Initial fetch of model specifications and SafeTensors metadata
  useEffect(() => {
    const controller = new AbortController()
    let active = true
    setLoading(true)
    setErr('')
    onResetFitKey()
    ;(async () => {
      const loadOnce = async () => fetchCompiledScene(model, controller.signal)

      try {
        let scene: CompiledModelScene
        try {
          scene = await loadOnce()
        } catch (firstErr: unknown) {
          if (!active || controller.signal.aborted) return
          if (firstErr && typeof firstErr === 'object' && 'name' in firstErr && firstErr.name === 'AbortError') {
            // Upstream shared request aborted while this mount is still active — retry cleanly
            scene = await loadOnce()
          } else {
            throw firstErr
          }
        }
        if (!active || controller.signal.aborted) return
        setCompiledScene(scene)
        setSpec(scene.archSpec)
        setTensors(scene.tensors)
        setInventoryCoverage(scene.evidence.inventory.coverage ?? null)
        setInventoryNote(scene.evidence.inventory.note ?? null)
        setLoading(false)
      } catch (e: unknown) {
        if (!active || controller.signal.aborted) return
        setErr(e instanceof Error ? e.message : 'Failed to load model specification')
        setLoading(false)
      }
    })()
    return () => {
      active = false
      controller.abort()
    }
    // Only fetch initial inventory on model change; layer-triggered shard fetches run below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model])

  // Re-fetch shards for newly selected text or vision layer on partial checkpoints
  useEffect(() => {
    if (!spec || !inventoryCoverage || inventoryCoverage.shardsNotInspected <= 0) return
    const controller = new AbortController()
    let active = true
    const applyInventory = (inv: InventoryResult) => {
      if (!active || !inv.tensors.length) return
      const updatedScene = getCachedCompiledScene(model)
      if (updatedScene) {
        setCompiledScene(updatedScene)
        setSpec(updatedScene.archSpec)
        setTensors(updatedScene.tensors)
        setInventoryCoverage(updatedScene.evidence.inventory.coverage ?? null)
        setInventoryNote(updatedScene.evidence.inventory.note ?? null)
        return
      }
      const annotated = annotate(inv.tensors)
      setTensors(annotated)
      setInventoryCoverage(inv.coverage ?? null)
      setInventoryNote(inv.note ?? null)
      setSpec(prev => {
        if (!prev) return prev
        const next = { ...prev }
        verifySpecAgainstTensors(next, annotated, inv.coverage)
        return next
      })
    }
    const runProbes = async () => {
      let latest: InventoryResult | null = null
      if (spec.modality !== 'vision') {
        latest = await fetchModelInventory(model, controller.signal, selectedLayer, 'main', 'text')
      }
      if (spec.vision) {
        latest = await fetchModelInventory(model, controller.signal, selectedVisionLayer, 'main', 'vision')
      }
      if (!latest) {
        latest = await fetchModelInventory(model, controller.signal, selectedLayer, 'main', 'text')
      }
      if (latest) applyInventory(latest)
    }
    runProbes().catch(() => {})
    return () => {
      active = false
      controller.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model, selectedLayer, selectedVisionLayer, inventoryCoverage?.shardsNotInspected, spec !== null])

  return { compiledScene, spec, tensors, inventoryCoverage, inventoryNote, err, loading }
}
