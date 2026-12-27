import { registerBlock3D } from '../atlas3dRegistry'
import type {
  BlockPlugin3D,
  ComposableBlock3DMotifContext,
  ComposableBlock3DMotifResult,
} from '../atlas3dTypes'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'
import { inferUnetComponentKind } from './detect'

/**
 * 3D Composable Motif Builder for Spatial U-Nets & Conv Pyramids (`block.unet`).
 * Renders encoder spatial pyramid prisms, an octahedral latent bottleneck,
 * and decoder upsampling stages with explicit skip-connection bridges.
 */
export function buildUnetComposableMotif3D(
  ctx: ComposableBlock3DMotifContext,
): ComposableBlock3DMotifResult {
  const kind = inferUnetComponentKind(ctx.node)
  const dxOff = -ctx.mainBlk.dx * 0.8

  if (kind === 'unet_down') {
    return appendComposableSatellite3D(ctx, [
      {
        suffix: 'down_pyr_1',
        label: 'ResBlock /2',
        desc: 'Strided spatial downsampling pyramid with doubled channels',
        role: 'vision',
        shape3d: 'prism',
        dxOff,
        dyOff: 0.6,
        dzOff: -1.6,
        w: 6.2,
        h: 5.4,
        d: 6.2,
        cells: [16, 16, 2],
      },
      {
        suffix: 'skip_tap',
        label: 'Skip Feature',
        desc: 'Saved high-resolution encoder feature map tapped for decoder concat',
        role: 'act',
        shape3d: 'plane',
        dxOff: dxOff - 8.4,
        dyOff: -0.6,
        dzOff: -2.8,
        w: 7.4,
        h: 5.2,
        d: 0.7,
        cells: [16, 16, 1],
      },
    ])
  }

  if (kind === 'unet_bottleneck') {
    return appendComposableSatellite3D(ctx, [
      {
        suffix: 'mid_core',
        label: 'Latent Core',
        desc: 'Lowest-resolution spatial bottleneck with global self-attention',
        role: 'adapter',
        shape3d: 'octahedron',
        dxOff,
        dyOff: 0.0,
        dzOff: -2.0,
        w: 6.8,
        h: 6.8,
        d: 6.8,
        cells: [8, 8, 4],
      },
      {
        suffix: 'mid_cond',
        label: 'Cross-Attn Ctx',
        desc: 'Text or spatial conditioning injected at the bottleneck',
        role: 'agg',
        shape3d: 'torus',
        dxOff: dxOff - 8.2,
        dyOff: 0.0,
        dzOff: -2.4,
        w: 5.2,
        h: 5.2,
        d: 2.2,
        cells: [12, 12, 1],
      },
    ])
  }

  return appendComposableSatellite3D(ctx, [
    {
      suffix: 'up_pyr_1',
      label: 'Upsample x2',
      desc: 'Transposed/nearest spatial upsampling expanding latent resolution',
      role: 'vision',
      shape3d: 'prism',
      dxOff,
      dyOff: 0.8,
      dzOff: -1.6,
      w: 6.8,
      h: 5.8,
      d: 6.8,
      cells: [16, 16, 2],
    },
    {
      suffix: 'skip_bridge',
      label: 'Skip Concat',
      desc: 'Long-range skip bridge merging matching encoder feature scale',
      role: 'act',
      shape3d: 'plane',
      dxOff: dxOff - 8.8,
      dyOff: 0.4,
      dzOff: -3.2,
      w: 7.8,
      h: 5.0,
      d: 0.7,
      cells: [16, 16, 1],
    },
  ])
}

export const unet3dPlugin: BlockPlugin3D = {
  blockId: 'block.unet',
  ownedFlowIds: ['flow_down_stages', 'flow_mid_bottleneck', 'flow_up_stages', 'flow_conv_pyramid'],
  matchesComposableNode: node => {
    const k = inferUnetComponentKind(node)
    return k === 'unet_down' || k === 'unet_bottleneck' || k === 'unet_up'
  },
  buildComposableMotif3D: buildUnetComposableMotif3D,
}

registerBlock3D(unet3dPlugin)
