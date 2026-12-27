/**
 * Tensor Bill-of-Materials (CSV / Markdown) and ArchSpec JSON bundle exporters.
 * Neutralizes CSV formula prefixes (`=`, `+`, `-`, `@`) so spreadsheets never execute cell values.
 */
import type { TensorInfo } from '../../graph/types'
import type { ArchSpec } from '../spec'

function csvCell(raw: string | number | null | undefined): string {
  let s = raw === null || raw === undefined ? '' : String(raw)
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`
  }
  return s
}

export function exportTensorBomCsv(tensors: TensorInfo[]): string {
  const header = ['name', 'layer', 'module', 'category', 'shape', 'dtype', 'numel', 'bytes', 'shard', 'verified'].join(',')
  const rows = tensors.map(t =>
    [
      csvCell(t.name),
      csvCell(t.layer ?? ''),
      csvCell(t.module),
      csvCell(t.category),
      csvCell(t.shape ? `[${t.shape.join('x')}]` : ''),
      csvCell(t.dtype ?? ''),
      csvCell(t.numel ?? ''),
      csvCell(t.bytes ?? ''),
      csvCell(t.shard),
      csvCell(t.is_verified_shape ? 'true' : 'false'),
    ].join(',')
  )
  return [header, ...rows].join('\n') + '\n'
}

export function exportTensorBomMarkdown(tensors: TensorInfo[], limit = 200): string {
  const lines = [
    '| Tensor | Layer | Module | Shape | Dtype | Bytes | Shard |',
    '| --- | --- | --- | --- | --- | --- | --- |',
  ]
  for (const t of tensors.slice(0, limit)) {
    const shape = t.shape ? `[${t.shape.join(', ')}]` : '—'
    lines.push(
      `| \`${t.name}\` | ${t.layer ?? '—'} | ${t.module} | ${shape} | ${t.dtype ?? '—'} | ${t.bytes ?? '—'} | \`${t.shard}\` |`
    )
  }
  if (tensors.length > limit) {
    lines.push('', `_Showing first ${limit} of ${tensors.length} tensors._`)
  }
  return lines.join('\n') + '\n'
}

export function exportArchBundleJson(modelId: string, spec: ArchSpec, tensors: TensorInfo[]): string {
  return JSON.stringify(
    {
      schema: 'skemora.bundle.v1',
      modelId,
      exportedAt: new Date().toISOString(),
      spec,
      tensorCount: tensors.length,
      tensors: tensors.map(t => ({
        name: t.name,
        layer: t.layer,
        module: t.module,
        category: t.category,
        shape: t.shape,
        dtype: t.dtype,
        numel: t.numel,
        bytes: t.bytes,
        shard: t.shard,
        is_verified_shape: t.is_verified_shape,
      })),
    },
    null,
    2
  )
}
