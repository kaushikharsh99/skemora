/**
 * Safe PyTorch `.pt` / `.pth` / `.bin` archive inspector (ZIP central directory +
 * strict non-executing allowlist pickle VM + TorchScript metadata awareness).
 */
import { computeTensorBytes } from '../../engine/quantization/dtypes'
import type { TensorShapeMeta } from '../../modular/evidence/types'
import { MAX_HEADER_BYTES, isZipMagic, readFileSlice } from '../common/binaryReader'
import type { FormatReadResult, FormatReader, FormatReaderOptions } from '../types'
import { parseSafePickle } from './safePickle'
import { listZipEntries, readZipEntryBytes } from './zipReader'

const PYTORCH_EXTS = ['.pt', '.pth', '.bin']

export const pytorchZipFormatReader: FormatReader = {
  id: 'pytorch_zip',
  extensions: PYTORCH_EXTS,
  canReadFile(fileName: string, prefix?: Uint8Array): boolean {
    const low = fileName.toLowerCase()
    if (PYTORCH_EXTS.some(ext => low.endsWith(ext))) return true
    return prefix ? isZipMagic(prefix) : false
  },
  async readFiles(files: File[], options?: FormatReaderOptions): Promise<FormatReadResult> {
    const ptFile = files.find(f => PYTORCH_EXTS.some(ext => f.name.toLowerCase().endsWith(ext)))
    if (!ptFile) throw new Error('Expected a .pt, .pth, or .bin PyTorch checkpoint file.')
    const maxBytes = options?.maxHeaderBytes ?? MAX_HEADER_BYTES
    const prefix = await readFileSlice(ptFile, 0, Math.min(8, ptFile.size))

    // Legacy non-ZIP raw pickle stream check (strictly non-executing VM)
    if (!isZipMagic(prefix)) {
      if (ptFile.size > maxBytes) {
        throw new Error(`Legacy non-ZIP pickle '${ptFile.name}' exceeds safe inspection cap (${Math.round(maxBytes / (1024 * 1024))} MB).`)
      }
      const raw = await readFileSlice(ptFile, 0, ptFile.size)
      const parsed = parseSafePickle(raw)
      const weightMap: Record<string, string> = {}
      const tensorMeta: Record<string, TensorShapeMeta> = {}
      const tensorBytes: Record<string, number | null> = {}
      for (const { name, desc } of parsed.tensors) {
        weightMap[name] = ptFile.name
        tensorMeta[name] = { shape: desc.shape, dtype: desc.dtype }
        const numel = desc.shape.reduce((a, b) => a * b, 1)
        tensorBytes[name] = computeTensorBytes(desc.dtype, numel)
      }
      return {
        format: 'pytorch_zip',
        sourceKind: 'local',
        rawConfig: null,
        weightMap,
        tensorMeta,
        tensorBytes,
        quantMeta: null,
        warnings: [...parsed.warnings, 'Legacy raw pickle archive inspected via non-executing allowlist VM'],
        unverifiedMetadata: { 'pytorch.container': 'raw_pickle' },
      }
    }

    const entries = await listZipEntries(ptFile)
    const pklEntry =
      entries.find(e => /(?:^|\/)data\.pkl$/.test(e.name)) ??
      entries.find(e => /(?:^|\/)constants\.pkl$/.test(e.name))
    const versionEntry = entries.find(e => /(?:^|\/)version$/.test(e.name))
    const codeEntries = entries.filter(e => /(?:^|\/)code\/.+\.py$/.test(e.name))

    const warnings: string[] = []
    const unverifiedMetadata: Record<string, string> = {
      'pytorch.container': 'zip',
      'pytorch.zip_entries': String(entries.length),
    }

    if (versionEntry && versionEntry.uncompressedSize <= 64) {
      const vb = await readZipEntryBytes(ptFile, versionEntry, 64)
      unverifiedMetadata['pytorch.format_version'] = new TextDecoder('utf-8').decode(vb).trim()
    }
    if (codeEntries.length > 0) {
      unverifiedMetadata['pytorch.torchscript_code_files'] = String(codeEntries.length)
      warnings.push(`Detected TorchScript archive (${codeEntries.length} code/*.py file(s)); code is never executed`)
    }
    if (!pklEntry) {
      throw new Error(`No data.pkl or constants.pkl found inside PyTorch ZIP archive '${ptFile.name}'.`)
    }

    const pklBytes = await readZipEntryBytes(ptFile, pklEntry, maxBytes)
    const parsed = parseSafePickle(pklBytes)
    warnings.push(...parsed.warnings)
    if (pklEntry.name.endsWith('constants.pkl')) {
      warnings.push('Extracted tensor metadata from TorchScript constants.pkl')
    }

    const weightMap: Record<string, string> = {}
    const tensorMeta: Record<string, TensorShapeMeta> = {}
    const tensorBytes: Record<string, number | null> = {}
    for (const { name, desc } of parsed.tensors) {
      weightMap[name] = ptFile.name
      tensorMeta[name] = { shape: desc.shape, dtype: desc.dtype }
      const numel = desc.shape.reduce((a, b) => a * b, 1)
      tensorBytes[name] = computeTensorBytes(desc.dtype, numel)
    }

    return {
      format: 'pytorch_zip',
      sourceKind: 'local',
      rawConfig: null,
      weightMap,
      tensorMeta,
      tensorBytes,
      quantMeta: null,
      warnings,
      unverifiedMetadata,
    }
  },
}
