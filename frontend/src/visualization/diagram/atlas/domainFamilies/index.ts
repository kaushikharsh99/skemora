/**
 * Modular Level-1 Domain Family 3D geometry profiles and motif builders for all 18 domain families.
 * Upgrades composable 3D Tensor Atlas blocks from uniform rectangles into domain-authentic 3D motifs
 * (e.g., RVQ depth codebooks, 3D frame cubes, orthogonal triplanes, 2D residue pairformer grids,
 * spectral Fourier slabs, tree split hierarchies, action chunking horizons, and dual-tower bridges).
 */
import type { ArchSpec } from '../../../../engine/spec'
import type { ConcreteTopologyNode, DomainFamilyId } from '../../../../engine/domains/types'
import { AtlasBuilder, type AtlasBlock, type AtlasRole, type AtlasShape3D, type FlowPair, seqLen } from '../core'

export interface DomainAtlasGeometry {
  w: number
  h: number
  d: number
  cells: [number, number, number]
  role?: AtlasRole
  dimY?: string
  accentColor: string
}

export interface DomainFamilyMotifResult {
  extraBlockIds: string[]
  extraFocusIds: string[]
  extraPairs: FlowPair[]
}

const DOMAIN_ACCENT: Record<DomainFamilyId, string> = {
  text: '#1d5bd6',
  vision: '#6d28d9',
  video: '#593d66',
  audio: '#0b7285',
  multimodal: '#be123c',
  spatial_3d: '#496e7d',
  time_series: '#24665f',
  graph: '#47608a',
  tabular: '#b45309',
  recommendation: '#14161a',
  science_physics: '#6d28d9',
  bio_omics: '#0b7285',
  robotics_control: '#be123c',
  world_models: '#536080',
  geospatial: '#830c29',
  medical: '#9e4736',
  biosignal: '#a6543a',
  classical_ml: '#5e6574',
}

export function accentColorForDomain(family: DomainFamilyId): string {
  return DOMAIN_ACCENT[family] ?? '#3b8c7a'
}

export function domainAwareNodeGeometry(
  family: DomainFamilyId,
  node: ConcreteTopologyNode,
  spec: ArchSpec,
  seqCols: number,
  nodeIndex: number,
  totalNodes: number
): DomainAtlasGeometry {
  const hidden = Math.max(64, spec.hidden_size || 512)
  const repeat = Math.max(1, node.repeatCount || 1)
  const accentColor = accentColorForDomain(family)

  switch (family) {
    case 'vision': {
      // Hierarchical spatial pyramid width tapering in early/mid stages, deeper Z channels
      const progress = totalNodes > 1 ? nodeIndex / (totalNodes - 1) : 0.5
      const widthScale = node.opKind === 'conv' ? 1.15 - 0.35 * progress : 1
      return {
        w: Math.max(12, seqLen(seqCols) * widthScale),
        h: node.opKind === 'conv' ? 9.6 : 7.8,
        d: node.opKind === 'conv' || node.opKind === 'renderer' ? 3.8 : 2.5,
        cells: [seqCols, Math.min(256, hidden), node.opKind === 'conv' ? 4 : 1],
        dimY: `${family} · spatial`,
        accentColor,
      }
    }
    case 'video':
    case 'world_models':
      return {
        w: seqLen(seqCols),
        h: repeat > 1 ? 10.2 : 8.2,
        d: 4.4,
        cells: [seqCols, Math.min(256, hidden), 4],
        dimY: `${family} · [T, H, W]`,
        accentColor,
      }
    case 'spatial_3d':
      return {
        w: seqLen(seqCols) * 0.95,
        h: 9.2,
        d: 5.2,
        cells: [seqCols, Math.min(192, hidden), 4],
        dimY: '3D Field / Triplane',
        accentColor,
      }
    case 'audio':
      return {
        w: seqLen(seqCols),
        h: node.opKind === 'renderer' || node.opKind === 'sampler' ? 8.6 : 7.4,
        d: node.opKind === 'sampler' ? 3.6 : 2.6,
        cells: [seqCols, node.opKind === 'conv' ? 80 : Math.min(256, hidden), node.opKind === 'sampler' ? 3 : 1],
        dimY: 'Mel / RVQ Wave',
        accentColor,
      }
    case 'bio_omics':
      return {
        w: seqLen(seqCols),
        h: /pair|triangle|fold|structure/i.test(`${node.label} ${node.badge}`) ? 10.8 : 8.0,
        d: 3.2,
        cells: [seqCols, seqCols, 2],
        dimY: '1D Seq / 2D Pair',
        accentColor,
      }
    case 'science_physics':
    case 'geospatial':
      return {
        w: seqLen(seqCols) * 1.05,
        h: 8.6,
        d: 3.4,
        cells: [seqCols, Math.min(256, hidden), 3],
        dimY: family === 'geospatial' ? 'Multi-Band Earth' : 'Spectral / Mesh PDE',
        accentColor,
      }
    case 'medical':
    case 'biosignal':
      return {
        w: seqLen(seqCols),
        h: 8.4,
        d: family === 'medical' ? 4.2 : 2.8,
        cells: [seqCols, Math.min(256, hidden), family === 'medical' ? 4 : 2],
        dimY: family === 'medical' ? '3D Anisotropic Slice' : 'Multi-Lead Signal',
        accentColor,
      }
    case 'robotics_control':
      return {
        w: seqLen(seqCols) * 1.05,
        h: node.opKind === 'head' || /action|chunk|flow/i.test(node.label) ? 9.0 : 7.6,
        d: 2.8,
        cells: [seqCols, Math.min(256, hidden), 2],
        dimY: 'Obs -> Action Horizon',
        accentColor,
      }
    case 'tabular':
    case 'classical_ml':
      return {
        w: Math.max(15, seqLen(seqCols) * 0.9),
        h: 7.4,
        d: 2.4,
        cells: [Math.max(4, Math.min(24, seqCols + 4)), 64, 1],
        dimY: family === 'classical_ml' ? 'Split / Kernel' : 'Row-Col Features',
        accentColor,
      }
    case 'graph':
      return {
        w: seqLen(seqCols) * 0.92,
        h: 8.2,
        d: 3.0,
        cells: [seqCols, Math.min(192, hidden), 2],
        dimY: 'Node-Edge Message',
        accentColor,
      }
    case 'recommendation':
      return {
        w: seqLen(seqCols) * 0.95,
        h: 7.8,
        d: 2.5,
        cells: [seqCols, Math.min(192, hidden), 1],
        dimY: 'User/Item Tower',
        accentColor,
      }
    case 'time_series':
      return {
        w: seqLen(seqCols) * 1.05,
        h: 7.6,
        d: 2.6,
        cells: [seqCols, Math.min(192, hidden), 2],
        dimY: 'Temporal Patch / Quantile',
        accentColor,
      }
    case 'multimodal':
      return {
        w: seqLen(seqCols),
        h: node.opKind === 'projector' || node.opKind === 'cross_attention' ? 8.8 : 7.8,
        d: node.opKind === 'projector' ? 3.2 : 2.6,
        cells: [seqCols, Math.min(256, hidden), 1],
        dimY: node.opKind === 'projector' ? 'Cross-Modal Bridge' : 'Multimodal Stream',
        accentColor,
      }
    default:
      return {
        w: node.opKind === 'head' ? seqLen(seqCols) : seqLen(seqCols),
        h: node.opKind === 'moe' ? 9.2 : node.opKind === 'attention' ? 8.4 : 7.4,
        d: node.opKind === 'moe' ? 3.2 : 2.4,
        cells: [seqCols, node.opKind === 'head' ? Math.min(512, spec.vocab_size ?? 1000) : Math.min(256, hidden), 1],
        dimY: 'Text / Sequence',
        accentColor,
      }
  }
}

export interface ComposableSatelliteSpec {
  suffix: string
  label: string
  desc: string
  role: AtlasRole
  shape3d?: AtlasShape3D
  dxOff: number
  dyOff: number
  dzOff: number
  w: number
  h: number
  d: number
  cells: [number, number, number]
}

export function appendComposableSatellite3D(
  opts: {
    b: AtlasBuilder
    domainFamily: DomainFamilyId
    node: ConcreteTopologyNode
    mainBlk: AtlasBlock
    opBlk: AtlasBlock
    stageId: string
    xc: number
    y: number
  },
  satSpecs: ComposableSatelliteSpec[],
): DomainFamilyMotifResult {
  const { b, domainFamily: family, node, mainBlk, opBlk, stageId, xc, y } = opts
  const extraBlockIds: string[] = []
  const extraFocusIds: string[] = []
  const extraPairs: FlowPair[] = []
  const accent = accentColorForDomain(family)

  for (const spec of satSpecs) {
    const sat = b.mk({
      id: `${node.id}__motif_${spec.suffix}`,
      name: spec.label,
      desc: spec.desc,
      role: spec.role,
      shape3d: spec.shape3d,
      xc: xc + spec.dxOff,
      top: y + spec.dyOff,
      z: mainBlk.z + spec.dzOff,
      w: spec.w,
      h: spec.h,
      d: spec.d,
      cells: spec.cells,
      shape: node.shapeStr,
      dimX: spec.label,
      dimY: family,
      tokenAxis: 'x',
      stream: family === 'vision' || family === 'video' ? 'vision' : family === 'multimodal' ? 'proj' : 'text',
      label: spec.label,
      labelSize: 0.64,
    })
    extraBlockIds.push(sat.id)
    extraFocusIds.push(sat.id)
    extraPairs.push({ dst: sat.id, a: mainBlk.id, b: opBlk.id })
    b.arrow(`arr_${sat.id}`, [mainBlk.x, mainBlk.y], [sat.x, sat.y], accent, [stageId], 0.75, mainBlk.z + 0.3)
  }

  return { extraBlockIds, extraFocusIds, extraPairs }
}
