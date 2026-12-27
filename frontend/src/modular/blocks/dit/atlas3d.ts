import { registerBlock3D } from '../atlas3dRegistry'
import type {
  BlockPlugin3D,
  ComposableBlock3DMotifContext,
  ComposableBlock3DMotifResult,
} from '../atlas3dTypes'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'
import { inferDitComponentKind } from './detect'

/**
 * 3D Composable Motif Builder for Diffusion Transformers & MMDiT (`block.dit`).
 * Renders sinusoidal timestep modulation rings (torus), clock dials (cylinder),
 * dual-stream image/text joint attention bridges, and AdaLN scale/shift rings.
 */
export function buildDitComposableMotif3D(
  ctx: ComposableBlock3DMotifContext,
): ComposableBlock3DMotifResult {
  const kind = inferDitComponentKind(ctx.node)
  const dxOff = -ctx.mainBlk.dx * 0.82
  if (kind === 'timestep_schedule') {
    return appendComposableSatellite3D(ctx, [
      {
        suffix: 'sigma_ring',
        label: 'Sigma / t',
        desc: 'Sinusoidal diffusion noise-level conditioning embedding',
        role: 'agg',
        shape3d: 'torus',
        dxOff,
        dyOff: 0.4,
        dzOff: -1.4,
        w: 6.4,
        h: 6.4,
        d: 2.8,
        cells: [16, 16, 1],
      },
      {
        suffix: 'freq_dial',
        label: 'Sin/Cos Freq',
        desc: 'Multi-frequency temporal Fourier projection dial',
        role: 'act',
        shape3d: 'cylinder',
        dxOff: dxOff - 8.2,
        dyOff: -0.2,
        dzOff: -2.2,
        w: 4.2,
        h: 5.2,
        d: 4.2,
        cells: [12, 16, 1],
      },
    ])
  }

  return appendComposableSatellite3D(ctx, [
    {
      suffix: 'adaln_ring',
      label: 'AdaLN Gate',
      desc: 'Adaptive LayerNorm scale, shift, and gate modulation ring',
      role: 'agg',
      shape3d: 'torus',
      dxOff,
      dyOff: 0.8,
      dzOff: -1.2,
      w: 6.2,
      h: 6.2,
      d: 2.6,
      cells: [16, 16, 1],
    },
    {
      suffix: 'joint_txt',
      label: 'Text Stream',
      desc: 'Parallel conditioning token stream for joint MMDiT attention',
      role: 'adapter',
      shape3d: 'plane',
      dxOff: dxOff - 8.8,
      dyOff: 1.4,
      dzOff: -2.8,
      w: 6.8,
      h: 5.2,
      d: 0.9,
      cells: [12, 16, 1],
    },
    {
      suffix: 'velocity_head',
      label: 'Flow v_theta',
      desc: 'Denoising velocity field update step over latent patches',
      role: 'vision',
      shape3d: 'prism',
      dxOff: dxOff - 4.4,
      dyOff: -4.2,
      dzOff: -3.2,
      w: 5.4,
      h: 5.4,
      d: 5.4,
      cells: [8, 12, 1],
    },
  ])
}

export const dit3dPlugin: BlockPlugin3D = {
  blockId: 'block.dit',
  ownedFlowIds: ['flow_dit_backbone', 'flow_mmdit_blocks'],
  matchesComposableNode: (node, spec) =>
    spec.subfamilyGraph?.domainFamily !== 'video' && inferDitComponentKind(node) !== null,
  buildComposableMotif3D: buildDitComposableMotif3D,
}

registerBlock3D(dit3dPlugin)
