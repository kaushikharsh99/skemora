import { useEffect, useRef, useState } from 'react'
import {
  fetchArchSpec,
  fetchModelInventory,
  HuggingFaceApiError,
  searchModels,
} from '../../../shared/api/api'
import type { ArchSpec } from '../../../shared/model-metadata/types'
import { EXAMPLES } from '../../../data/curatedModels'
import type { TensorInfo } from '../../../graph/types'
import { cleanCompareModelId, type CompareModelSuggestion } from '../diagramHelpers'

export function useCompareController(model: string, diagramReady = true) {
  const [showCompareModal, setShowCompareModal] = useState(false)
  const compareDialogRef = useRef<HTMLDialogElement>(null)
  const compareTriggerRef = useRef<HTMLButtonElement | null>(null)
  const compareInputRef = useRef<HTMLInputElement>(null)
  const placingCompareFocus = useRef(false)
  const [compareModel, setCompareModel] = useState(
    () => EXAMPLES.find(e => e.category === 'llm' && e.id !== model)?.id ?? EXAMPLES[0]?.id ?? ''
  )
  const [compareSpec, setCompareSpec] = useState<ArchSpec | null>(null)
  const [compareTensors, setCompareTensors] = useState<TensorInfo[]>([])
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)
  const [compareSuggestions, setCompareSuggestions] = useState<CompareModelSuggestion[]>([])
  const [compareSearchLoading, setCompareSearchLoading] = useState(false)
  const [compareSearchError, setCompareSearchError] = useState<string | null>(null)
  const [showCompareSuggestions, setShowCompareSuggestions] = useState(false)
  const hasVisibleCompareSuggestions = showCompareSuggestions && compareSuggestions.length > 0
  const [compareHighlightIdx, setCompareHighlightIdx] = useState(-1)

  useEffect(() => {
    if (showCompareModal) {
      // Place focus without opening suggestions or starting an extra search.
      placingCompareFocus.current = true
      const dialog = compareDialogRef.current
      if (dialog && !dialog.open) dialog.showModal()
      compareInputRef.current?.focus({ preventScroll: true })
      placingCompareFocus.current = false
      return
    }

    const trigger = compareTriggerRef.current
    if (!trigger) return
    compareTriggerRef.current = null
    setShowCompareSuggestions(false)
    if (trigger.isConnected) trigger.focus({ preventScroll: true })
  }, [showCompareModal, diagramReady])

  // Search Hugging Face only while the comparison input is active.
  useEffect(() => {
    if (!showCompareModal || !showCompareSuggestions) {
      setCompareSuggestions([])
      setCompareSearchLoading(false)
      setCompareSearchError(null)
      return
    }

    const query = compareModel.trim()
    if (!query || /^(?:https?:\/\/)?(?:www\.)?huggingface\.co\//i.test(query)) {
      setCompareSuggestions([])
      setCompareSearchLoading(false)
      setCompareSearchError(null)
      return
    }

    const controller = new AbortController()
    setCompareSearchLoading(true)
    setCompareSearchError(null)
    const timer = setTimeout(() => {
      searchModels(query, controller.signal)
        .then(results => {
          if (!controller.signal.aborted) {
            setCompareSuggestions(results)
            setCompareHighlightIdx(-1)
          }
        })
        .catch(err => {
          if (controller.signal.aborted) return
          setCompareSuggestions([])
          setCompareSearchError(
            err instanceof Error
              ? `Could not search Hugging Face models: ${err.message}`
              : 'Could not search Hugging Face models. Check your connection and try again.'
          )
        })
        .finally(() => {
          if (!controller.signal.aborted) setCompareSearchLoading(false)
        })
    }, 250)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [showCompareModal, showCompareSuggestions, compareModel])

  // Debounced fetch comparison model spec for complete model IDs and Hugging Face URLs.
  useEffect(() => {
    if (!showCompareModal) return
    const cleaned = cleanCompareModelId(compareModel)
    if (!cleaned) {
      setCompareSpec(null)
      setCompareTensors([])
      setCompareLoading(false)
      setCompareError(null)
      return
    }
    const controller = new AbortController()
    setCompareLoading(true)
    setCompareError(null)
    const timer = setTimeout(() => {
      Promise.all([
        fetchArchSpec(cleaned, controller.signal),
        fetchModelInventory(cleaned, controller.signal).catch(() => null),
      ])
        .then(([s, inv]) => {
          if (!controller.signal.aborted) {
            setCompareSpec(s)
            setCompareTensors(inv?.tensors ?? [])
            setCompareLoading(false)
          }
        })
        .catch(err => {
          if (controller.signal.aborted) return
          setCompareSpec(null)
          setCompareTensors([])
          setCompareLoading(false)
          setCompareError(
            err instanceof HuggingFaceApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : String(err)
          )
        })
    }, 350)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [showCompareModal, compareModel])

  const selectCompareSuggestion = (modelId: string) => {
    setCompareModel(modelId)
    setCompareSpec(null)
    setCompareError(null)
    setCompareLoading(false)
    setShowCompareSuggestions(false)
    setCompareHighlightIdx(-1)
  }

  return {
    showCompareModal,
    setShowCompareModal,
    compareDialogRef,
    compareTriggerRef,
    compareInputRef,
    placingCompareFocus,
    compareModel,
    setCompareModel,
    compareSpec,
    setCompareSpec,
    compareTensors,
    compareLoading,
    setCompareLoading,
    compareError,
    setCompareError,
    compareSuggestions,
    setCompareSuggestions,
    compareSearchLoading,
    compareSearchError,
    setCompareSearchError,
    setShowCompareSuggestions,
    hasVisibleCompareSuggestions,
    compareHighlightIdx,
    setCompareHighlightIdx,
    selectCompareSuggestion,
  }
}

export type CompareController = ReturnType<typeof useCompareController>
