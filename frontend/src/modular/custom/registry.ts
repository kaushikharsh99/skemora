/**
 * Level-3 Sparse Custom Showcase Registry (`src/modular/custom/registry.ts`).
 */
import type { ArchSpec } from '../../engine/spec'
import type { ArchetypeContext } from '../archetypes/types'
import { SHOWCASE_INDEX, SHOWCASE_LOADERS, type ShowcaseIndexEntry } from './index.generated'
import { showcaseToCustomSpec, type CustomArchitectureSpec, type CustomShowcaseRecord } from './types'

export * from './types'

const LOADED_BY_ID = new Map<string, CustomShowcaseRecord>()
const LOADED_PROMISES = new Map<string, Promise<CustomShowcaseRecord | null>>()
const REPO_TO_ENTRY = new Map<string, ShowcaseIndexEntry>()

for (const entry of SHOWCASE_INDEX) {
  for (const r of entry.repoIds) {
    REPO_TO_ENTRY.set(r.toLowerCase(), entry)
  }
}

export function getShowcaseIndexEntry(repoId?: string | null): ShowcaseIndexEntry | null {
  if (!repoId) return null
  return REPO_TO_ENTRY.get(repoId.trim().toLowerCase()) ?? null
}

export function resolveShowcaseSync(repoId?: string | null): CustomShowcaseRecord | null {
  const entry = getShowcaseIndexEntry(repoId)
  if (!entry) return null
  return LOADED_BY_ID.get(entry.id) ?? null
}

export function resolveShowcaseSpecSync(repoId?: string | null): CustomArchitectureSpec | null {
  const loaded = resolveShowcaseSync(repoId)
  if (loaded) return showcaseToCustomSpec(loaded)
  const idx = getShowcaseIndexEntry(repoId)
  if (!idx) return null
  return {
    archKey: idx.id,
    displayName: idx.displayName,
    family: idx.family,
    paperOrFamily: idx.displayName,
    architectureSummary: idx.displayName,
    distinctiveMechanisms: [],
    isCustomCurated: true,
  }
}

export async function loadShowcaseById(id: string): Promise<CustomShowcaseRecord | null> {
  const cached = LOADED_BY_ID.get(id)
  if (cached) return cached
  let p = LOADED_PROMISES.get(id)
  if (!p) {
    const loader = SHOWCASE_LOADERS[id]
    if (!loader) return null
    p = loader().then(rec => {
      LOADED_BY_ID.set(id, rec)
      return rec
    })
    LOADED_PROMISES.set(id, p)
  }
  return p
}

export async function preloadShowcaseForRepo(repoId?: string | null): Promise<CustomShowcaseRecord | null> {
  const entry = getShowcaseIndexEntry(repoId)
  if (!entry) return null
  return loadShowcaseById(entry.id)
}

export async function preloadAllShowcases(): Promise<CustomShowcaseRecord[]> {
  const all = await Promise.all(SHOWCASE_INDEX.map(e => loadShowcaseById(e.id)))
  return all.filter((x): x is CustomShowcaseRecord => Boolean(x))
}

export function applyCustomShowcaseToSpec(
  spec: ArchSpec,
  showcase: CustomShowcaseRecord | null,
  ctx?: ArchetypeContext
): ArchSpec {
  if (!showcase) return spec
  const mergedBranches = showcase.branches?.length
    ? [
        ...(spec.side_branches ?? []).filter(
          existing => !showcase.branches!.some(b => b.id === existing.id),
        ),
        ...showcase.branches,
      ]
    : spec.side_branches
  let next: ArchSpec = {
    ...spec,
    customArch: showcaseToCustomSpec(showcase),
    ...(mergedBranches?.length ? { side_branches: mergedBranches } : {}),
  }
  if (showcase.mode === 'bespoke' && showcase.customBuild && ctx) {
    next = { ...next, ...showcase.customBuild(ctx) }
  }
  if (showcase.stageOverrides && next.subfamilyGraph) {
    const updatedNodes = next.subfamilyGraph.nodes.map(node => {
      const ov = showcase.stageOverrides?.[node.id]
      if (!ov) return node
      return {
        ...node,
        ...(ov.label ? { label: ov.label } : {}),
        ...(ov.badge ? { badge: ov.badge } : {}),
        ...(ov.formula ? { formula: ov.formula } : {}),
        ...(ov.summary ? { summary: ov.summary } : {}),
        ...(ov.innerBlocks
          ? {
              innerBlocks: ov.innerBlocks,
              subModules: ov.innerBlocks.map(b => b.label),
            }
          : {}),
      }
    })
    next = {
      ...next,
      subfamilyGraph: {
        ...next.subfamilyGraph,
        nodes: updatedNodes,
        ...(showcase.leftCallouts?.length ? { customLeftCallouts: showcase.leftCallouts } : {}),
        ...(showcase.rightCallouts?.length ? { customRightCallouts: showcase.rightCallouts } : {}),
      },
    }
  } else if (next.subfamilyGraph && (showcase.leftCallouts?.length || showcase.rightCallouts?.length)) {
    next = {
      ...next,
      subfamilyGraph: {
        ...next.subfamilyGraph,
        ...(showcase.leftCallouts?.length ? { customLeftCallouts: showcase.leftCallouts } : {}),
        ...(showcase.rightCallouts?.length ? { customRightCallouts: showcase.rightCallouts } : {}),
      },
    }
  }
  return next
}
