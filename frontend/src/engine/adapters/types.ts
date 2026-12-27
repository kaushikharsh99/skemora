/**
 * Types for PEFT / fine-tuning adapter parsing and scene overlay (`src/engine/adapters/`).
 */

export type AdapterKind =
  | 'lora'
  | 'dora'
  | 'rslora'
  | 'ia3'
  | 'oft'
  | 'controlnet'
  | 'ip_adapter'
  | 'unknown'

export interface ParsedAdapterConfig {
  kind: AdapterKind
  peftType: string
  baseModelNameOrPath: string | null
  r: number | null
  loraAlpha: number | null
  loraDropout: number | null
  /** Effective scaling factor (`lora_alpha / r`, or `lora_alpha / sqrt(r)` for rsLoRA). */
  scaling: number | null
  useDora: boolean
  useRsLora: boolean
  targetModules: string[]
  targetModulesRegex: string | null
  modulesToSave: string[]
  feedforwardModules: string[]
  biasMode: string | null
  fanInFanOut: boolean
  taskType: string | null
  /** Raw unverified source label (e.g., file name or repo id). */
  sourceLabel?: string | null
}

export interface AdapterTargetBinding {
  baseTensorName: string
  moduleName: string
  layer: number | null
  shape: [number, number] | number[]
  kind: 'target_module' | 'module_to_save' | 'side_branch'
  adapterParams: number
  baseParams: number
}

export interface AdapterOverlaySummary {
  config: ParsedAdapterConfig
  bindings: AdapterTargetBinding[]
  matchedModules: string[]
  unmatchedTargets: string[]
  /** Ratio `[0, 1]` of requested `targetModules` that matched at least one base tensor. */
  matchRate: number
  trainableParams: number
  baseParams: number
  /** Percentage of trainable params relative to `baseParams + trainableParams` (or `baseParams`). */
  trainablePct: number
  warnings: string[]
  layersTouched: number[]
}
