import { registerBlock3D } from '../atlas3dRegistry'
import type { BlockPlugin3D } from '../atlas3dTypes'
import { inferUnetComponentKind } from './detect'

export const unet3dPlugin: BlockPlugin3D = {
  blockId: 'block.unet',
  ownedFlowIds: ['flow_down_stages', 'flow_mid_bottleneck', 'flow_up_stages', 'flow_conv_pyramid'],
  matchesComposableNode: node => {
    const k = inferUnetComponentKind(node)
    return k === 'unet_down' || k === 'unet_bottleneck' || k === 'unet_up'
  },
}

registerBlock3D(unet3dPlugin)
