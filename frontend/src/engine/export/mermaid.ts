/**
 * Mermaid (`flowchart TD`) exporter for Skemora `DiagramLayout`.
 */
import type { ArchSpec } from '../spec'
import type { DiagramLayout } from '../semantic/types'

function mermaidId(raw: string): string {
  const clean = String(raw).replace(/[^A-Za-z0-9_]/g, '_')
  return /^[0-9]/.test(clean) ? `n_${clean}` : clean || 'node'
}

function escapeMermaidLabel(text: string): string {
  return String(text)
    .replace(/"/g, '#quot;')
    .replace(/\[/g, '#91;')
    .replace(/\]/g, '#93;')
    .replace(/[<>]/g, ' ')
    .replace(/\r?\n/g, ' ')
    .trim()
}

export function exportLayoutToMermaid(layout: DiagramLayout, spec: ArchSpec): string {
  const lines: string[] = [
    'flowchart TD',
    `  %% ${escapeMermaidLabel(spec.name)} (${spec.modality})`,
  ]
  const nodeIds = new Set<string>()
  for (const node of layout.allNodes.values()) {
    const id = mermaidId(node.id)
    if (nodeIds.has(id)) continue
    nodeIds.add(id)
    const label = escapeMermaidLabel(
      node.shape_str ? `${node.label} (${node.shape_str})` : node.label
    )
    lines.push(`  ${id}["${label}"]`)
  }
  const allEdges = [...(layout.spineEdges ?? []), ...(layout.internalEdges ?? [])]
  for (const edge of allEdges) {
    const src = mermaidId(edge.fromId)
    const dst = mermaidId(edge.toId)
    if (!nodeIds.has(src) || !nodeIds.has(dst)) continue
    if (edge.label) {
      lines.push(`  ${src} -->|"${escapeMermaidLabel(edge.label)}"| ${dst}`)
    } else {
      lines.push(`  ${src} --> ${dst}`)
    }
  }
  return lines.join('\n') + '\n'
}
