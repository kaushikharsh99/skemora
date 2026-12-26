/**
 * Shared types for pluggable checkpoint format readers (`src/formats/`).
 * Every reader returns a normalized `FormatReadResult` with zero fabrication
 * and explicit provenance/warnings so callers can feed `ModelEvidence` or local bundles directly.
 */
import type { QuantizationInfo } from '../engine/domains/types'
import type { TensorShapeMeta } from '../modular/evidence/types'

export type CheckpointFormatId =
  | 'safetensors'
  | 'gguf'
  | 'onnx'
  | 'pytorch_zip'
  | 'tflite'
  | 'coreml'
  | 'dcp_metadata'
  | 'diffusers_single_file'

export interface FormatGraphNode {
  id: string
  opType: string
  name?: string
  inputs: string[]
  outputs: string[]
  attrs?: Record<string, string | number | boolean | number[]>
}

export interface FormatGraphEdge {
  from: string
  to: string
  tensor: string
}

export interface FormatGraphIR {
  format: CheckpointFormatId
  name: string
  opsetVersion?: number | null
  nodes: FormatGraphNode[]
  edges: FormatGraphEdge[]
  inputs: Array<{ name: string; dtype: string | null; shape: number[] | null }>
  outputs: Array<{ name: string; dtype: string | null; shape: number[] | null }>
  externalDataRefs?: Array<{ tensor: string; location: string; offset?: number; length?: number }>
}

export interface FormatReadResult {
  format: CheckpointFormatId
  sourceKind: 'local' | 'remote_range'
  rawConfig: Record<string, unknown> | null
  weightMap: Record<string, string>
  tensorMeta: Record<string, TensorShapeMeta>
  /** Exact byte sizes when known from the format header (e.g. GGML block types or ZIP storage sizes). */
  tensorBytes?: Record<string, number | null>
  quantMeta: QuantizationInfo | null
  graphIr?: FormatGraphIR
  warnings: string[]
  /** Unverified creator labels (e.g. SafeTensors __metadata__, GGUF general.*, ONNX doc_string). */
  unverifiedMetadata: Record<string, string>
  /** Missing shard filenames detected from naming patterns or manifests. */
  missingShards?: string[]
  expectedShards?: number
}

export interface FormatReaderOptions {
  signal?: AbortSignal
  fetchFn?: typeof fetch
  maxHeaderBytes?: number
}

export interface FormatReader {
  readonly id: CheckpointFormatId
  readonly extensions: readonly string[]
  canReadFile(fileName: string, prefix?: Uint8Array): boolean
  readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult>
}
