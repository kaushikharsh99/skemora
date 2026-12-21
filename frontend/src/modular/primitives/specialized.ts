/**
 * Domain-Specialized Primitive Adapters (`src/modular/primitives/specialized.ts`).
 *
 * Blueprint definitions live inside vertical `block.specialized` (`../blocks/specialized`).
 */
import type { ComponentPrimitive } from './types'

export { SPECIALIZED_BLUEPRINTS } from '../blocks/specialized'

export const GRAPH_MP_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.graph_mp',
  category: 'specialized',
  displayName: 'Graph Message Passing / Equivariant MPNN',
  matchesEvidence(_e, spec) {
    return (
      spec?.domainClassification?.domainFamily === 'graph' ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'graph_mp'))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const SPATIAL_3D_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.spatial_3d',
  category: 'specialized',
  displayName: '3D Geometric / Gaussian Splat / NeRF Field',
  matchesEvidence(_e, spec) {
    return (
      spec?.domainClassification?.domainFamily === 'spatial_3d' ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'spatial_3d'))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const BIO_STRUCTURE_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.bio_structure',
  category: 'specialized',
  displayName: 'Bio / Physics Pairformer & SE(3) Structure Module',
  matchesEvidence(_e, spec) {
    const f = spec?.domainClassification?.domainFamily
    return (
      f === 'bio_omics' ||
      f === 'science_physics' ||
      Boolean(spec?.subfamilyGraph?.nodes.some(n => n.componentKind === 'scientific_field'))
    )
  },
  atlasFlowIds() {
    return []
  },
}

export const TIME_SERIES_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.time_series',
  category: 'specialized',
  displayName: 'Temporal Patching & Probabilistic Forecast Head',
  matchesEvidence(_e, spec) {
    return spec?.domainClassification?.domainFamily === 'time_series'
  },
  atlasFlowIds() {
    return []
  },
}

export const TABULAR_TREE_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.tabular_tree',
  category: 'specialized',
  displayName: 'Tabular Column Tokenizer & Tree/ICL Ensemble',
  matchesEvidence(_e, spec) {
    const f = spec?.domainClassification?.domainFamily
    return f === 'tabular' || f === 'classical_ml'
  },
  atlasFlowIds() {
    return []
  },
}

export const WORLD_DYNAMICS_PRIMITIVE: ComponentPrimitive = {
  id: 'prim.world_dynamics',
  category: 'specialized',
  displayName: 'Latent World Rollout & Action Chunk Policy',
  matchesEvidence(_e, spec) {
    const f = spec?.domainClassification?.domainFamily
    return f === 'world_models' || f === 'robotics_control'
  },
  atlasFlowIds() {
    return []
  },
}
