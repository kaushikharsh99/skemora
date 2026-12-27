/**
 * Graphviz DOT (`digraph`) exporter for Skemora `DiagramLayout`.
 */
import type { ArchSpec } from '../spec'
import type { DiagramLayout } from '../semantic/types'

function dotId(raw: string): string {
  return `"${String(raw).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`
}

function dotLabel(raw: string): string {
  return String(raw).replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\r?\n/g, '\\n')
}

export function exportLayoutToDot(layout: DiagramLayout, spec: ArchSpec): string {
  const lines: string[] = [
    'digraph SkemoraModel {',
    '  rankdir=TB;',
    '  node [shape=box, style=rounded, fontname="Helvetica"];',
    `  label="${dotLabel(`${spec.name} (${spec.modality})`)}";`,
    '  labelloc=t;',
  ]
  const nodeIds = new Set<string>()
  for (const node of layout.allNodes.values()) {
    nodeIds.add(node.id)
    const lbl = node.shape_str ? `${node.label}\\n${node.shape_str}` : node.label
    lines.push(`  ${dotId(node.id)} [label="${dotLabel(lbl)}"];`)
  }
  const allEdges = [...(layout.spineEdges ?? []), ...(layout.internalEdges ?? [])]
  for (const edge of allEdges) {
    if (!nodeIds.has(edge.fromId) || !nodeIds.has(edge.toId)) continue
    const attr = edge.label ? ` [label="${dotLabel(edge.label)}"]` : ''
    lines.push(`  ${dotId(edge.fromId)} -> ${dotId(edge.toId)}${attr};`)
  }
  lines.push('}')
  return lines.join('\n') + '\n'
}
