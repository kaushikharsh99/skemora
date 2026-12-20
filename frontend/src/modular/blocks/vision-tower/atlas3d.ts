import type { FlowPrediction, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import type { ArchSpec } from '../../../engine/spec'
import {
  ACT_COLOR,
  GAP_X,
  GAP_Y,
  WEIGHT_COLOR,
  featLen,
  fmtNum,
  sectionHeader,
  type AtlasBlock,
  type ColumnState,
} from '../../../visualization/diagram/atlas/core'
import { registerBlock3D } from '../atlas3dRegistry'

export function buildVisionInput(
  st: ColumnState,
  spec: ArchSpec,
  grid: VisionPatchGrid,
  Tv: number,
  top: number,
) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const p = grid.patchSize
  const w = grid.patchWidth ?? p
  const tp = v.temporal_patch_size ?? 1
  const patchIn = grid.channels * p * w * (v.patch_embed_kind === 'conv3d' ? tp : 1)
  sectionHeader(
    b,
    'vimg_hdr',
    'Image input and patch embedding',
    `${grid.imageWidth}x${grid.imageHeight} image -> ${grid.rows}x${grid.cols} patches of ${p}x${w}px -> ${Tv} vectors of ${fmtNum(Hv)}`,
    WT / 2 + 4,
    top + 0.4,
    ['image_input', 'patch_embed'],
  )
  const side = 22
  const img = b.mk({
    id: 'image',
    name: 'Input image',
    desc: `The image is cut into a ${grid.rows}x${grid.cols} grid of ${p}x${w}-pixel patches. Each patch becomes one token.`,
    role: 'vision',
    render: 'image',
    xc: 0,
    w: side,
    top: top - 3.2,
    h: side,
    d: 0.4,
    cells: [grid.cols, grid.rows, 1],
    shape: `[${grid.channels}, ${grid.imageHeight}, ${grid.imageWidth}]`,
    stream: 'vision',
    gridRows: grid.rows,
    gridCols: grid.cols,
    label: null,
  })
  const yE = img.y - side / 2 - GAP_Y - 1
  const wp = b.mk({
    id: 'w_patch',
    name: 'Patch embedding W_P',
    desc: `A learned ${v.patch_embed_kind === 'conv3d' ? '3D convolution' : v.patch_embed_kind === 'linear' ? 'linear projection' : 'convolution'}: each flattened patch of ${fmtNum(patchIn)} pixel values is projected to ${fmtNum(Hv)} features.`,
    role: 'weight',
    right: -WT / 2 - GAP_X,
    w: featLen(patchIn),
    top: yE,
    h: fH,
    cells: [patchIn, Hv, 1],
    shape: `[${fmtNum(patchIn)}, ${fmtNum(Hv)}]`,
    dimX: `${grid.channels}x${p}x${w}${v.patch_embed_kind === 'conv3d' ? `x${tp}` : ''}`,
    dimY: `C = ${fmtNum(Hv)}`,
    stream: 'vision',
  })
  const res0 = b.mk({
    id: 'v_resid0',
    name: 'Patch embeddings',
    desc: `One column per patch${grid.hasCls ? ' (plus a learned [CLS] summary token)' : ''}${grid.numRegisters ? ` and ${grid.numRegisters} register tokens` : ''}. This starts the vision residual stream.`,
    role: 'act',
    xc: 0,
    w: WT,
    top: yE,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('image_input', 'focus', [], [img.id])
  b.flow('patch_embed', 'matmul', [{ dst: res0.id, a: img.id, b: wp.id }])
  b.flow('cls_pos_embed', 'map', [{ dst: res0.id, a: res0.id }])
  b.flow('vision_pre_norm', 'map', [{ dst: res0.id, a: res0.id }])
  b.arrow('a_img_res', [0, img.y - side / 2 - 0.2], [0, yE + 0.4], ACT_COLOR, ['patch_embed'])
  b.arrow('a_wp_res', [-WT / 2 - GAP_X + 0.2, yE - fH / 2], [-WT / 2 - 0.4, yE - fH / 2], WEIGHT_COLOR, ['patch_embed'])
  return { res0, bottom: yE - fH }
}

export function buildVisionOutput(
  st: ColumnState,
  spec: ArchSpec,
  Tv: number,
  top: number,
  residIn: AtlasBlock,
  predictions: FlowPrediction[],
) {
  const { b, WT } = st
  const v = spec.vision!
  const Hv = v.hidden_size
  const fH = featLen(Hv)
  const lnR = -WT / 2 - GAP_X
  const lnC = lnR - WT / 2
  const y = top - 3.2
  sectionHeader(
    b,
    'vout_hdr',
    'Vision output',
    v.head_type === 'classifier' ? `post-norm -> [CLS] -> ${fmtNum(v.num_labels ?? 1000)} class scores` : 'post-norm -> visual features',
    WT / 2 + 4,
    top + 0.4,
    ['vision_post_norm', 'vision_head'],
  )
  const post = b.mk({
    id: 'v_post',
    name: `Post ${v.norm_type === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'}`,
    desc: 'Final normalization of every patch vector after the last vision layer.',
    role: 'act',
    xc: lnC,
    w: WT,
    top: y,
    h: fH,
    cells: [Tv, Hv, 1],
    shape: `[${Tv}, ${fmtNum(Hv)}]`,
    dimX: `N = ${Tv}`,
    dimY: `C = ${fmtNum(Hv)}`,
    tokenAxis: 'x',
    stream: 'vision',
  })
  b.flow('vision_post_norm', 'map', [{ dst: post.id, a: residIn.id }])
  b.arrow('a_vres_post', [-WT * 0.22, y - fH * 0.3], [lnR + 0.3, y - fH * 0.3], ACT_COLOR, ['vision_post_norm'])
  b.stream('vs_final', residIn.y - residIn.dy / 2, y - fH * 0.3, WT * 0.38, ['vision_post_norm'])
  let bottom = y - fH
  if (spec.modality === 'vision') {
    const nl = v.num_labels ?? v.projection_dim ?? 1000
    const wh = b.mk({
      id: 'w_vhead',
      name: v.head_type === 'classifier' ? 'Classifier W_cls' : 'Head projection',
      desc: v.head_type === 'classifier' ? `Maps the [CLS] vector to ${fmtNum(nl)} class scores.` : `Projects pooled features to ${fmtNum(nl)} dims.`,
      role: 'weight',
      right: lnC - WT / 2 - GAP_X,
      w: featLen(nl),
      top: y,
      h: fH,
      cells: [nl, Hv, 1],
      shape: `[${fmtNum(Hv)}, ${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      dimY: `C = ${fmtNum(Hv)}`,
      stream: 'vision',
    })
    const logits = b.mk({
      id: 'v_logits',
      name: v.head_type === 'classifier' ? 'Class scores' : 'Image embedding',
      desc: 'One score per class (or one feature per output dim) for the whole image.',
      role: 'agg',
      right: wh.x + wh.dx / 2,
      w: featLen(nl),
      top: y - fH - GAP_Y,
      h: 1.4,
      cells: [nl, 1, 1],
      shape: `[${fmtNum(nl)}]`,
      dimX: `K = ${fmtNum(nl)}`,
      stream: 'vision',
    })
    const preds = b.mk({
      id: 'v_predictions',
      name: 'Top classes',
      desc: 'Highest-scoring classes (illustrative values; no weights are loaded in the browser).',
      role: 'io',
      render: 'predictions',
      left: WT / 2 + 4,
      w: 32,
      top: y - fH - GAP_Y + 2,
      h: (32 * (150 + Math.max(1, Math.min(5, predictions.length || 1)) * 104)) / 1000,
      d: 0.5,
      cells: [1, 1, 1],
      shape: 'top-k',
      stream: 'vision',
      predictions,
      label: null,
    })
    b.flow('vision_head', 'matmul', [{ dst: logits.id, a: post.id, b: wh.id }], [preds.id])
    b.arrow('a_wh', [wh.x, y - fH - 0.2], [wh.x, y - fH - GAP_Y + 0.4], WEIGHT_COLOR, ['vision_head'], 0.9)
    bottom = Math.min(logits.y - logits.dy / 2, preds.y - preds.dy / 2)
  }
  return { post, bottom }
}

registerBlock3D({
  blockId: 'block.vision_tower',
  ownedFlowIds: [
    'image_input',
    'patch_embed',
    'cls_pos_embed',
    'vision_pre_norm',
    'vision_post_norm',
    'vision_head',
  ],
})
