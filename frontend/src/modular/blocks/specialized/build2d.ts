import type { SemanticNode } from '../../../engine/semantic/types'
import type { Block2DContext } from '../types'
import type { SpecializedDetectedSpec } from './detect'

const DOMAIN_BADGE: Record<string, string> = {
  graph: 'GNN MPNN',
  tabular: 'TABULAR',
  classical_ml: 'TREE / ML',
  world_models: 'WORLD',
  robotics_control: 'VLA / ACT',
  spatial_3d: '3D FIELD',
  science_physics: 'FNO / PDE',
  bio_omics: 'PAIRFORMER',
  time_series: 'FORECAST',
  recommendation: 'TWO-TOWER',
  geospatial: 'SPECTRAL',
  medical: '3D VOL',
  biosignal: 'BIOSIG',
  video: 'SPATIOTEMP',
}

/**
 * Builds a structured 2D SemanticNode summarizing non-LLM specialized domain mechanisms.
 */
export function buildSpecialized2D(detected: SpecializedDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { idPrefix, component } = ctx
  const badge = DOMAIN_BADGE[detected.domainFamily] ?? detected.domainFamily.toUpperCase()
  const H = detected.hiddenSize

  return {
    id: `${idPrefix}_specialized`,
    kind: 'structural_component',
    label: `${detected.domainFamily.replace(/_/g, ' ').toUpperCase()} Operator Stack`,
    sublabel: detected.kinds.length > 0 ? detected.kinds.join(' -> ') : `Domain-specialized pipeline [${H}d]`,
    badge,
    component,
    params: null,
    verified_params: null,
    estimated_params: null,
    param_source: 'unknown',
    shape_str: `[B, N_dom, ${H}]`,
    is_expandable: false,
    default_detail_level: 1,
  }
}
