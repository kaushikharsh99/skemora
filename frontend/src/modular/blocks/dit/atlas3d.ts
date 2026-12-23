import { registerBlock3D } from '../atlas3dRegistry'
import type { BlockPlugin3D } from '../atlas3dTypes'
import { inferDitComponentKind } from './detect'

export const dit3dPlugin: BlockPlugin3D = {
  blockId: 'block.dit',
  ownedFlowIds: ['flow_dit_backbone', 'flow_mmdit_blocks'],
  matchesComposableNode: (node, spec) =>
    spec.subfamilyGraph?.domainFamily !== 'video' && inferDitComponentKind(node) !== null,
}

registerBlock3D(dit3dPlugin)
