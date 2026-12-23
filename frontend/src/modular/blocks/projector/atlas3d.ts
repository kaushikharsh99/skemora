import type { VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import type { ArchSpec } from '../../../engine/spec'
import {
  ACT_COLOR,
  GAP_X,
  GAP_Y,
  WEIGHT_COLOR,
  featLen,
  fmtNum,
  sectionHeader,
  seqLen,
  type AtlasBlock,
  type ColumnState,
} from '../../../visualization/diagram/atlas/core'
import { registerBlock3D } from '../atlas3dRegistry'
import { appendComposableSatellite3D } from '../../../visualization/diagram/atlas/domainFamilies'

export function buildProjector(
  st: ColumnState,
  spec: ArchSpec,
  grid: VisionPatchGrid,
  Tv: number,
  top: number,
  visOut: AtlasBlock,
) {
  const { b, WT } = st
  const pr = spec.projector!
  const Nm = Math.max(1, grid.mergedTokens || Math.floor(Tv / Math.max(1, pr.spatial_merge_size ** 2)))
  const WTm = seqLen(Nm)
  const y = top - 3.2
  const isGemmaPool = pr.kind === 'gemma3_avg_pool_proj'
  sectionHeader(
    b,
    'proj_hdr',
    isGemmaPool ? 'Projector: AvgPool2d + linear' : 'Projector: vision -> language space',
    isGemmaPool
      ? `${Tv} patches -> ${pr.spatial_merge_size}x${pr.spatial_merge_size} AvgPool2d (${Nm} tokens) -> ${fmtNum(pr.out_dim)} text space`
      : `${Tv} patches -> ${Nm} image tokens of ${fmtNum(pr.out_dim)} (the text model\u2019s width)`,
    WT / 2 + 4,
    top + 0.4,
    ['projector_merger'],
  )
  const merged = b.mk({
    id: 'p_merged',
    name: isGemmaPool
      ? `AvgPool2d (${pr.spatial_merge_size}x${pr.spatial_merge_size})`
      : pr.spatial_merge_size > 1
        ? `${pr.spatial_merge_size}x${pr.spatial_merge_size} merged patches`
        : 'Selected patches',
    desc: isGemmaPool
      ? `2D average pooling (${pr.spatial_merge_size}x${pr.spatial_merge_size} window) downsamples ${Tv} vision patches into ${Nm} tokens of ${fmtNum(pr.in_dim)} dims, then mm_soft_emb_norm rescales each vector.`
      : pr.spatial_merge_size > 1
        ? `Neighboring ${pr.spatial_merge_size}x${pr.spatial_merge_size} patches are concatenated into one vector, cutting the token count by ${pr.spatial_merge_size ** 2}x.`
        : 'Vision features handed to the projector.',
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: y,
    h: featLen(pr.in_dim),
    cells: [Nm, pr.in_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.in_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `${fmtNum(pr.in_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  let stageTop = y - merged.dy - GAP_Y
  let linearIn = merged
  if (isGemmaPool) {
    const softNorm = b.mk({
      id: 'p_norm',
      name: 'mm_soft_emb_norm',
      desc: `Per-token RMSNorm over the ${fmtNum(pr.in_dim)}-dim pooled vision vectors before linear projection.`,
      role: 'agg',
      xc: 0,
      w: WTm,
      top: stageTop,
      h: Math.max(1.8, featLen(pr.in_dim) * 0.42),
      cells: [Nm, pr.in_dim, 1],
      shape: `[${Nm}, ${fmtNum(pr.in_dim)}]`,
      dimX: `N' = ${Nm}`,
      stream: 'proj',
    })
    b.flow('proj_avg_pool', 'map', [{ dst: softNorm.id, a: merged.id }])
    b.arrow('a_pool_norm', [0, merged.y - merged.dy / 2 - 0.2], [0, stageTop + 0.4], ACT_COLOR, ['proj_avg_pool', 'projector_merger'])
    linearIn = softNorm
    stageTop = softNorm.y - softNorm.dy / 2 - GAP_Y
  }
  const yW = stageTop
  const wproj = b.mk({
    id: 'w_proj',
    name: isGemmaPool ? 'mm_input_projection' : pr.kind === 'linear' ? 'W_proj' : 'Projector MLP',
    desc: isGemmaPool
      ? `Learned linear projection (no bias) mapping normalized ${fmtNum(pr.in_dim)}-dim pooled vision embeddings to ${fmtNum(pr.out_dim)}-dim decoder embeddings.`
      : `Learned ${pr.kind === 'linear' ? 'linear layer' : '2-layer MLP'} mapping ${fmtNum(pr.in_dim)} -> ${fmtNum(pr.out_dim)} so image tokens live in the same space as word embeddings.`,
    role: 'weight',
    right: -WTm / 2 - GAP_X,
    w: featLen(pr.in_dim),
    top: yW,
    h: featLen(pr.out_dim),
    cells: [pr.in_dim, pr.out_dim, pr.kind === 'linear' || isGemmaPool ? 1 : 2],
    shape: `[${fmtNum(pr.in_dim)}, ${fmtNum(pr.out_dim)}]`,
    dimX: fmtNum(pr.in_dim),
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    stream: 'proj',
  })
  const out = b.mk({
    id: 'p_out',
    name: 'Image tokens',
    desc: `${Nm} visual tokens, each a ${fmtNum(pr.out_dim)}-dim vector ready to sit next to the text tokens.`,
    role: 'adapter',
    xc: 0,
    w: WTm,
    top: yW,
    h: featLen(pr.out_dim),
    cells: [Nm, pr.out_dim, 1],
    shape: `[${Nm}, ${fmtNum(pr.out_dim)}]`,
    dimX: `N' = ${Nm}`,
    dimY: `C = ${fmtNum(pr.out_dim)}`,
    tokenAxis: 'x',
    stream: 'proj',
  })
  b.flow('projector_merger', 'map', [{ dst: merged.id, a: visOut.id }], [wproj.id, out.id, ...(linearIn !== merged ? [linearIn.id] : [])])
  for (const k of ['proj_spatial_merge', 'proj_pixel_unshuffle', 'proj_avg_pool']) b.flow(k, 'map', [{ dst: merged.id, a: visOut.id }])
  for (const k of ['proj_mlp', 'proj_linear']) b.flow(k, 'matmul', [{ dst: out.id, a: linearIn.id, b: wproj.id }])
  b.arrow('a_vis_merge', [0, visOut.y - visOut.dy / 2 - 0.2], [0, y + 0.4], ACT_COLOR, ['projector_merger'])
  b.arrow('a_merge_out', [0, linearIn.y - linearIn.dy / 2 - 0.2], [0, yW + 0.4], ACT_COLOR, ['proj_mlp', 'proj_linear'])
  b.arrow('a_wproj_out', [-WTm / 2 - GAP_X + 0.2, out.y], [-WTm / 2 - 0.4, out.y], WEIGHT_COLOR, ['proj_mlp', 'proj_linear'])
  return { out, bottom: yW - out.dy }
}

registerBlock3D({
  blockId: 'block.projector',
  ownedFlowIds: [
    'projector_merger',
    'proj_spatial_merge',
    'proj_pixel_unshuffle',
    'proj_avg_pool',
    'proj_mlp',
    'proj_linear',
    'mm_fusion',
    'cross_attention',
  ],
  matchesComposableNode: (node, spec) =>
    spec.subfamilyGraph?.domainFamily === 'multimodal' &&
    (node.opKind === 'projector' || node.opKind === 'cross_attention'),
  buildComposableMotif3D: ctx =>
    appendComposableSatellite3D(ctx, [
      {
        suffix: 'align',
        label: 'Modality Align',
        desc: 'Shared latent embedding space projection',
        role: 'adapter',
        dxOff: -ctx.mainBlk.dx * 0.74,
        dyOff: 0,
        dzOff: -1.4,
        w: 8.2,
        h: 4.0,
        d: 1.2,
        cells: [8, 32, 1],
      },
    ]),
})
