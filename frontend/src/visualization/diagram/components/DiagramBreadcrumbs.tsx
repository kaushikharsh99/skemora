import { Fragment, useMemo } from 'react'
import type { DiagramLayout, SemanticNode } from '../../../engine/semantic/types'

export interface DiagramBreadcrumbsProps {
  semanticTree: SemanticNode | null
  layout: DiagramLayout | null
  selectedNodeId: string | null
  focusedNodeId: string | null
  onSelectRoot: () => void
  onSelectCrumb: (nodeId: string) => void
  onExitFocus?: () => void
}

function findPathInTree(root: SemanticNode | null, targetId: string): SemanticNode[] {
  if (!root) return []
  const path: SemanticNode[] = []
  const dfs = (node: SemanticNode): boolean => {
    path.push(node)
    if (node.id === targetId) return true
    if (node.children) {
      for (const ch of node.children) {
        if (dfs(ch)) return true
      }
    }
    path.pop()
    return false
  }
  return dfs(root) ? path.slice(1) : []
}

export function DiagramBreadcrumbs({
  semanticTree,
  layout,
  selectedNodeId,
  focusedNodeId,
  onSelectRoot,
  onSelectCrumb,
  onExitFocus,
}: DiagramBreadcrumbsProps) {
  const activeId = selectedNodeId || focusedNodeId
  const crumbs = useMemo(() => {
    if (!activeId) return []
    const treePath = findPathInTree(semanticTree, activeId)
    if (treePath.length > 0) return treePath.map(n => ({ id: n.id, label: n.label }))
    const node = layout?.allNodes.get(activeId)
    return node ? [{ id: node.id, label: node.label }] : []
  }, [semanticTree, layout, activeId])

  if (crumbs.length === 0 && !focusedNodeId) return null

  return (
    <nav className="diagram-breadcrumbs" aria-label="Architecture breadcrumb trail">
      <button type="button" className="diagram-crumb-btn" onClick={onSelectRoot}>
        Model
      </button>
      {crumbs.map((c, idx) => {
        const isLast = idx === crumbs.length - 1
        return (
          <Fragment key={c.id}>
            <span className="diagram-crumb-sep" aria-hidden="true">/</span>
            <button
              type="button"
              className={`diagram-crumb-btn${isLast ? ' is-current' : ''}`}
              aria-current={isLast ? 'location' : undefined}
              onClick={() => onSelectCrumb(c.id)}
            >
              {c.label}
            </button>
          </Fragment>
        )
      })}
      {focusedNodeId && onExitFocus && (
        <button type="button" className="btn-exit-focus" style={{ marginLeft: 'auto' }} onClick={onExitFocus}>
          Exit focus
        </button>
      )}
    </nav>
  )
}
