/**
 * Unified format reader registry dispatching by file extension or binary magic bytes.
 */
import { MAX_HEADER_BYTES, readFileSlice } from './common/binaryReader'
import {
  coreMlFormatReader,
  dcpMetadataFormatReader,
  detectDiffusersSingleFileCheckpoint,
  tfliteFormatReader,
} from './edgeAndDist/reader'
import { ggufFormatReader } from './gguf/reader'
import { onnxFormatReader } from './onnx/reader'
import { pytorchZipFormatReader } from './pytorch/reader'
import type { FormatReader } from './types'

export const FORMAT_READERS: readonly FormatReader[] = [
  ggufFormatReader,
  onnxFormatReader,
  pytorchZipFormatReader,
  tfliteFormatReader,
  coreMlFormatReader,
  dcpMetadataFormatReader,
]

export const SUPPORTED_LOCAL_CHECKPOINT_EXTENSIONS = [
  '.safetensors',
  '.gguf',
  '.onnx',
  '.pt',
  '.pth',
  '.bin',
  '.tflite',
  '.mlmodel',
  '.metadata',
  '.json',
] as const

export async function resolveFormatReaderForFiles(files: File[]): Promise<FormatReader | null> {
  for (const f of files) {
    const prefix = await readFileSlice(f, 0, Math.min(8, f.size))
    for (const reader of FORMAT_READERS) {
      if (reader.canReadFile(f.name, prefix)) return reader
    }
  }
  return null
}

export {
  MAX_HEADER_BYTES,
  coreMlFormatReader,
  dcpMetadataFormatReader,
  detectDiffusersSingleFileCheckpoint,
  ggufFormatReader,
  onnxFormatReader,
  pytorchZipFormatReader,
  tfliteFormatReader,
}
export type { FormatGraphEdge, FormatGraphIR, FormatGraphNode, FormatReadResult, FormatReader, FormatReaderOptions } from './types'
