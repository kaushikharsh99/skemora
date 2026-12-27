import { registerBlock3D } from '../atlas3dRegistry'
import type {
  BlockPlugin3D,
  ComposableBlock3DMotifContext,
  ComposableBlock3DMotifResult,
} from '../atlas3dTypes'
import {
  appendComposableSatellite3D,
  type ComposableSatelliteSpec,
} from '../../../visualization/diagram/atlas/domainFamilies'

function collectSpecializedSatellites(ctx: ComposableBlock3DMotifContext): ComposableSatelliteSpec[] {
  const { domainFamily: family, subfamilyId, node, mainBlk, nodeIndex, totalNodes } = ctx
  const isMidStage = nodeIndex === Math.floor(totalNodes / 2)
  const isHeadStage = nodeIndex === totalNodes - 1

  if ((family === 'spatial_3d' && (isMidStage || node.opKind === 'renderer')) || subfamilyId.includes('triplane')) {
    return [
      {
        suffix: 'tri_xy',
        label: 'Triplane XY',
        desc: 'Spatial X-Y planar feature sheet',
        role: 'vision',
        shape3d: 'plane',
        dxOff: -mainBlk.dx * 0.72,
        dyOff: 1.5,
        dzOff: -2.2,
        w: 7.5,
        h: 5.4,
        d: 0.45,
        cells: [16, 16, 1],
      },
      {
        suffix: 'tri_xz',
        label: 'Triplane XZ',
        desc: 'Orthogonal X-Z depth plane',
        role: 'adapter',
        shape3d: 'plane',
        dxOff: -mainBlk.dx * 0.72,
        dyOff: -3.2,
        dzOff: -5.2,
        w: 7.5,
        h: 1.2,
        d: 5.4,
        cells: [16, 1, 16],
      },
      {
        suffix: 'tri_yz',
        label: 'Triplane YZ',
        desc: 'Orthogonal Y-Z lateral radiance plane',
        role: 'act',
        shape3d: 'plane',
        dxOff: -mainBlk.dx * 0.72 - 5.0,
        dyOff: 0.4,
        dzOff: -4.2,
        w: 0.65,
        h: 5.4,
        d: 5.4,
        cells: [1, 16, 16],
      },
      {
        suffix: 'field_core',
        label: 'Radiance Core',
        desc: 'Central 3DGS / NeRF volumetric feature query point',
        role: 'agg',
        shape3d: 'octahedron',
        dxOff: -mainBlk.dx * 0.72 - 1.0,
        dyOff: 0.2,
        dzOff: -3.6,
        w: 3.4,
        h: 3.4,
        d: 3.4,
        cells: [8, 8, 2],
      },
    ]
  }
  if ((family === 'video' || family === 'world_models') && (node.opKind === 'attention' || node.opKind === 'sampler' || isMidStage)) {
    const sats: ComposableSatelliteSpec[] = [0, 1, 2].map(f => ({
      suffix: `frame_t${f + 1}`,
      label: f === 0 ? 'Frame t' : `Frame t+${f}`,
      desc: `Spatiotemporal video latent frame slice ${f + 1}`,
      role: f === 1 ? 'act' : 'vision',
      shape3d: 'plane',
      dxOff: -mainBlk.dx * 0.75 - f * 2.2,
      dyOff: 1.2 - f * 1.1,
      dzOff: -1.6 - f * 2.4,
      w: 7.4,
      h: 5.0,
      d: 0.6,
      cells: [8, 8, 2],
    }))
    if (family === 'world_models') {
      sats.push({
        suffix: 'action_rollout',
        label: 'Action z_{t+1}',
        desc: 'Closed-loop action-conditioned latent transition ring',
        role: 'adapter',
        shape3d: 'torus',
        dxOff: -mainBlk.dx * 0.75 - 7.8,
        dyOff: -2.0,
        dzOff: -3.0,
        w: 5.8,
        h: 5.8,
        d: 2.2,
        cells: [8, 12, 1],
      })
    }
    return sats
  }
  if (family === 'bio_omics' && (isMidStage || /pair|fold|structure/i.test(`${node.label} ${subfamilyId}`))) {
    return [
      {
        suffix: 'pairformer',
        label: '2D Pair Matrix',
        desc: 'Square [L, L, D_pair] residue-residue triangle update',
        role: 'agg',
        shape3d: 'plane',
        dxOff: -mainBlk.dx * 0.76,
        dyOff: 0.5,
        dzOff: -1.4,
        w: 7.4,
        h: 7.4,
        d: 0.85,
        cells: [12, 12, 1],
      },
      {
        suffix: 'helix_coil',
        label: 'Sequence Helix',
        desc: 'Linear residue/nucleotide backbone cylinder',
        role: 'act',
        shape3d: 'cylinder',
        dxOff: -mainBlk.dx * 0.76 - 8.6,
        dyOff: 0.2,
        dzOff: -2.0,
        w: 3.4,
        h: 6.4,
        d: 3.4,
        cells: [16, 12, 1],
      },
    ]
  }
  if (family === 'science_physics' && isMidStage) {
    return [
      {
        suffix: 'fft_modes',
        label: 'FFT Modes k_x,k_y',
        desc: 'Truncated low-frequency Fourier spectral convolution ring',
        role: 'agg',
        shape3d: 'torus',
        dxOff: -mainBlk.dx * 0.76,
        dyOff: 0.5,
        dzOff: -1.6,
        w: 6.8,
        h: 6.8,
        d: 2.2,
        cells: [12, 12, 1],
      },
    ]
  }
  if (family === 'geospatial' && (nodeIndex === 0 || isMidStage)) {
    return [0, 1, 2].map(b => ({
      suffix: `band_${b}`,
      label: b === 0 ? 'RGB Band' : b === 1 ? 'NIR Band' : 'SAR Band',
      desc: 'Multispectral optical/SAR wavelength slice',
      role: b === 1 ? 'act' : 'vision',
      shape3d: 'plane',
      dxOff: -mainBlk.dx * 0.76 - b * 2.0,
      dyOff: 0.8 - b * 0.9,
      dzOff: -1.4 - b * 2.0,
      w: 7.4,
      h: 4.8,
      d: 0.55,
      cells: [8, 8, 1],
    }))
  }
  if (family === 'graph' && isMidStage) {
    return [
      {
        suffix: 'nbr_l',
        label: 'Neighbor h_u',
        desc: '1-hop neighborhood message node',
        role: 'act',
        shape3d: 'octahedron',
        dxOff: -mainBlk.dx * 0.78,
        dyOff: 1.4,
        dzOff: -1.4,
        w: 4.4,
        h: 4.4,
        d: 4.4,
        cells: [6, 12, 1],
      },
      {
        suffix: 'nbr_r',
        label: 'Neighbor h_v',
        desc: 'Secondary hop aggregated neighborhood node',
        role: 'vision',
        shape3d: 'octahedron',
        dxOff: -mainBlk.dx * 0.78 - 6.6,
        dyOff: -2.2,
        dzOff: -2.6,
        w: 4.2,
        h: 4.2,
        d: 4.2,
        cells: [6, 12, 1],
      },
      {
        suffix: 'edge_uv',
        label: 'Edge e_{uv}',
        desc: 'Pairwise edge feature message conduit',
        role: 'agg',
        shape3d: 'cylinder',
        dxOff: -mainBlk.dx * 0.78 - 3.3,
        dyOff: -0.6,
        dzOff: -2.0,
        w: 2.2,
        h: 5.2,
        d: 2.2,
        cells: [6, 12, 1],
      },
    ]
  }
  if ((family === 'classical_ml' || family === 'tabular') && isMidStage) {
    return [
      {
        suffix: 'split_root',
        label: 'Split x_i <= tau',
        desc: 'Decision node feature threshold diamond',
        role: 'agg',
        shape3d: 'octahedron',
        dxOff: -mainBlk.dx * 0.78 - 3.0,
        dyOff: 2.2,
        dzOff: -1.6,
        w: 4.6,
        h: 4.6,
        d: 4.6,
        cells: [6, 6, 1],
      },
      {
        suffix: 'leaf_l',
        label: 'Leaf <= tau',
        desc: 'Axis-aligned feature threshold left branch',
        role: 'act',
        shape3d: 'prism',
        dxOff: -mainBlk.dx * 0.78,
        dyOff: -2.6,
        dzOff: -1.4,
        w: 4.8,
        h: 4.0,
        d: 4.8,
        cells: [4, 8, 1],
      },
      {
        suffix: 'leaf_r',
        label: 'Leaf > tau',
        desc: 'Axis-aligned feature threshold right branch',
        role: 'adapter',
        shape3d: 'prism',
        dxOff: -mainBlk.dx * 0.78 - 6.6,
        dyOff: -2.6,
        dzOff: -1.4,
        w: 4.8,
        h: 4.0,
        d: 4.8,
        cells: [4, 8, 1],
      },
    ]
  }
  if (family === 'robotics_control' && isHeadStage) {
    return [
      {
        suffix: 'horizon',
        label: 'Chunk H=50',
        desc: 'Continuous multi-step motor trajectory horizon',
        role: 'adapter',
        shape3d: 'prism',
        dxOff: -mainBlk.dx * 0.76,
        dyOff: 0,
        dzOff: -1.4,
        w: 6.8,
        h: 4.8,
        d: 6.8,
        cells: [16, 7, 1],
      },
    ]
  }
  if (family === 'time_series' && isHeadStage) {
    return [
      {
        suffix: 'quantiles',
        label: 'q10 / q50 / q90',
        desc: 'Probabilistic forecast distribution quantile fan',
        role: 'agg',
        shape3d: 'prism',
        dxOff: -mainBlk.dx * 0.76,
        dyOff: 0.4,
        dzOff: -1.4,
        w: 6.4,
        h: 5.2,
        d: 6.4,
        cells: [12, 9, 1],
      },
      {
        suffix: 'season_ring',
        label: 'Seasonality',
        desc: 'Periodic temporal phase embedding loop',
        role: 'act',
        shape3d: 'torus',
        dxOff: -mainBlk.dx * 0.76 - 7.8,
        dyOff: 0,
        dzOff: -2.0,
        w: 5.0,
        h: 5.0,
        d: 2.0,
        cells: [16, 8, 1],
      },
    ]
  }
  if (family === 'recommendation' && (isMidStage || isHeadStage)) {
    return [
      {
        suffix: 'ann_score',
        label: 'Dot(u, v)',
        desc: 'Sublinear top-K MIPS candidate similarity',
        role: 'adapter',
        shape3d: 'octahedron',
        dxOff: -mainBlk.dx * 0.76,
        dyOff: 0,
        dzOff: -1.4,
        w: 5.4,
        h: 5.4,
        d: 5.4,
        cells: [8, 16, 1],
      },
    ]
  }
  if (family === 'medical' && nodeIndex === 0) {
    return [0, 1, 2].map(sl => ({
      suffix: `ct_slice_${sl}`,
      label: sl === 0 ? 'Axial Slice z' : `Slice z+${sl}`,
      desc: 'Volumetric CT/MRI axial slice stack',
      role: sl === 1 ? 'act' : 'vision',
      shape3d: 'plane',
      dxOff: -mainBlk.dx * 0.76 - sl * 2.0,
      dyOff: 0.8 - sl * 0.8,
      dzOff: -1.4 - sl * 2.2,
      w: 7.4,
      h: 5.0,
      d: 0.6,
      cells: [8, 8, 2],
    }))
  }
  if (family === 'biosignal' && nodeIndex === 0) {
    return [0, 1, 2].map(ch => ({
      suffix: `lead_${ch}`,
      label: ch === 0 ? 'Lead bank' : `Ch ${ch * 8 + 1}..`,
      desc: 'Spatially mapped physiological signal channels',
      role: ch === 1 ? 'agg' : 'act',
      shape3d: 'cylinder',
      dxOff: -mainBlk.dx * 0.76 - ch * 3.8,
      dyOff: 0.6 - ch * 0.6,
      dzOff: -1.4 - ch * 0.8,
      w: 3.0,
      h: 5.2,
      d: 3.0,
      cells: [12, 8, 1],
    }))
  }
  return []
}

export function buildSpecializedComposableMotif3D(
  ctx: ComposableBlock3DMotifContext,
): ComposableBlock3DMotifResult {
  const sats = collectSpecializedSatellites(ctx)
  if (sats.length === 0) {
    return { extraBlockIds: [], extraFocusIds: [], extraPairs: [] }
  }
  return appendComposableSatellite3D(ctx, sats)
}

export const specialized3dPlugin: BlockPlugin3D = {
  blockId: 'block.specialized',
  ownedFlowIds: [
    'flow_graph_mp',
    'flow_spatial_3d',
    'flow_sci_operator',
    'flow_ts_forecast',
    'flow_tabular',
    'flow_world_rollout',
  ],
  matchesComposableNode: (_node, spec) => {
    const family = spec.subfamilyGraph?.domainFamily
    return Boolean(
      family &&
        family !== 'text' &&
        family !== 'audio' &&
        family !== 'multimodal' &&
        family !== 'vision',
    )
  },
  buildComposableMotif3D: buildSpecializedComposableMotif3D,
}

registerBlock3D(specialized3dPlugin)
