import type { ConcreteTopologyNode, DomainFamilyId } from '../../../engine/domains/types'
import type { BlockDetectContext } from '../types'

export type SpecializedBlueprintKind =
  | 'graph_mp'
  | 'tabular_tree'
  | 'tabular_attn'
  | 'world_dynamics'
  | 'action_policy'
  | 'spatial_3d'
  | 'scientific_field'

export interface SpecializedDetectedSpec {
  domainFamily: DomainFamilyId
  hiddenSize: number
  kinds: SpecializedBlueprintKind[]
}

const SPECIALIZED_DOMAINS = new Set<DomainFamilyId>([
  'graph',
  'tabular',
  'classical_ml',
  'world_models',
  'robotics_control',
  'spatial_3d',
  'science_physics',
  'bio_omics',
  'time_series',
  'recommendation',
  'geospatial',
  'medical',
  'biosignal',
  'video',
])

export function inferSpecializedComponentKind(
  node: Pick<ConcreteTopologyNode, 'id' | 'label' | 'badge' | 'summary' | 'componentKind' | 'opKind'>,
  domainFamily?: DomainFamilyId,
  _subfamilyId = '',
): SpecializedBlueprintKind | null {
  if (
    node.componentKind === 'graph_mp' ||
    node.componentKind === 'tabular_tree' ||
    node.componentKind === 'tabular_attn' ||
    node.componentKind === 'world_dynamics' ||
    node.componentKind === 'action_policy' ||
    node.componentKind === 'spatial_3d' ||
    node.componentKind === 'scientific_field'
  ) {
    return node.componentKind
  }
  const text = `${node.id} ${node.label} ${node.badge} ${node.summary}`.toLowerCase().replace(/[_-]+/g, ' ')
  if (node.opKind === 'graph_mp' || domainFamily === 'graph' || /\b(?:message pass(?:ing)?|gnn|gat|gatv2|graph)\b/.test(text)) {
    return 'graph_mp'
  }
  if (/\b(?:tree|trees|xgboost|lightgbm|catboost|random forest|boosted|gbdt|decision split)\b/.test(text)) {
    return 'tabular_tree'
  }
  if (domainFamily === 'tabular') return 'tabular_attn'
  if (domainFamily === 'world_models' || /\b(?:world|rollout|imagination|dynamics|dreamer|jepa)\b/.test(text)) {
    return 'world_dynamics'
  }
  if (domainFamily === 'robotics_control' || /\b(?:action|actions|policy|mpc|servo|trajectory|vla)\b/.test(text)) {
    return 'action_policy'
  }
  if (domainFamily === 'spatial_3d' || /\b(?:splat|splatting|nerf|voxel|voxels|point cloud|mesh|occupancy|gaussian)\b/.test(text)) {
    return 'spatial_3d'
  }
  if (
    domainFamily === 'science_physics' ||
    domainFamily === 'bio_omics' ||
    /\b(?:fourier|fno|pde|pairformer|evoformer|msa|protein|dna|rna|quantum)\b/.test(text)
  ) {
    return 'scientific_field'
  }
  return null
}

export function detectSpecialized(ctx: BlockDetectContext): SpecializedDetectedSpec | null {
  const { spec } = ctx
  const ir = spec.subfamilyGraph
  const family = ir?.domainFamily ?? spec.domainClassification?.domainFamily
  if (!family) return null
  const sfId = ir?.subfamilyId ?? ''
  const kinds = new Set<SpecializedBlueprintKind>()
  for (const node of ir?.nodes ?? []) {
    const k = inferSpecializedComponentKind(node, family, sfId)
    if (k) kinds.add(k)
  }
  if (kinds.size === 0 && !SPECIALIZED_DOMAINS.has(family)) {
    return null
  }
  return {
    domainFamily: family,
    hiddenSize: spec.hidden_size || 768,
    kinds: Array.from(kinds),
  }
}
