import type { ConcreteTopologyNode } from '../../../engine/domains/types'
import type { BlockDetectContext } from '../types'

export type DitBlueprintKind = 'dit_block' | 'timestep_schedule'

export interface DitDetectedSpec {
  hiddenSize: number
  numBlocks: number
  isMmDit: boolean
  hasTimestep: boolean
  hasDitBlock: boolean
}

export function inferDitComponentKind(
  node: Pick<ConcreteTopologyNode, 'id' | 'label' | 'badge' | 'summary' | 'componentKind' | 'opKind'>,
  _subfamilyId = '',
): DitBlueprintKind | null {
  if (node.componentKind === 'dit_block' || node.componentKind === 'timestep_schedule') {
    return node.componentKind
  }
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary}`.toLowerCase()
  if (/\b(?:timestep|sinusoid|noise_sched|sigma|noise_level)\b/.test(text)) {
    return 'timestep_schedule'
  }
  if (
    /\b(?:mmdit|dit|adaln|denoising_step|flow_step)\b/.test(text) &&
    (node.opKind === 'attention' || node.opKind === 'renderer' || node.opKind === 'sampler')
  ) {
    return 'dit_block'
  }
  return null
}

export function detectDit(ctx: BlockDetectContext): DitDetectedSpec | null {
  const { spec } = ctx
  const nodes = spec.subfamilyGraph?.nodes ?? []
  const sfId = spec.subfamilyGraph?.subfamilyId ?? ''
  let hasTimestep = false
  let hasDitBlock = false
  for (const node of nodes) {
    const k = inferDitComponentKind(node, sfId)
    if (k === 'timestep_schedule') hasTimestep = true
    if (k === 'dit_block') hasDitBlock = true
  }
  const hasStructuralDit = Boolean(
    spec.structural?.componentNames?.some(c => /transformer|dit|mmdit/i.test(c)) &&
      /dit|mmdit|flux|sd3|wan|diffusion/i.test(`${spec.name} ${sfId}`),
  )
  if (!hasTimestep && !hasDitBlock && !hasStructuralDit) {
    return null
  }
  return {
    hiddenSize: spec.hidden_size || 1536,
    numBlocks: spec.num_layers || 24,
    isMmDit: /mmdit|flux|sd3/i.test(`${spec.name} ${sfId}`),
    hasTimestep,
    hasDitBlock: hasDitBlock || hasStructuralDit,
  }
}
