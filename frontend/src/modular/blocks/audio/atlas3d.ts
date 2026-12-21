import { registerBlock3D } from '../atlas3dRegistry'
import type { BlockPlugin3D } from '../atlas3dTypes'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'

export const audio3dPlugin: BlockPlugin3D = {
  blockId: 'block.audio',
  ownedFlowIds: ['flow_audio_in', 'flow_frontend', 'flow_rvq', 'flow_vocoder'],
  matchesComposableNode: (node, spec) => {
    const family = spec.subfamilyGraph?.domainFamily
    if (family !== 'audio') return false
    if (node.componentKind === 'rvq_codebook') return true
    const text = `${node.id} ${node.label} ${node.badge} ${node.summary} ${spec.subfamilyGraph?.subfamilyId ?? ''}`.toLowerCase()
    return /\b(?:rvq|codebook|quantiz\w*|encodec|mimi|dac|snac|soundstream)\b/.test(text) && node.opKind !== 'io'
  },
  buildComposableMotif3D: ctx =>
    appendComposableSatellite3D(ctx, [
      {
        suffix: 'rvq_q1',
        label: 'RVQ L1..K',
        desc: 'Multi-codebook residual vector quantizer stack',
        role: 'adapter',
        dxOff: -ctx.mainBlk.dx * 0.74,
        dyOff: 0,
        dzOff: -2.6,
        w: 8.2,
        h: 3.8,
        d: 2.2,
        cells: [8, 32, 3],
      },
    ]),
}

registerBlock3D(audio3dPlugin)
