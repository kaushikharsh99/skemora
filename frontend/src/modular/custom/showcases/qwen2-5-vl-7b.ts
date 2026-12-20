import type { CustomShowcaseRecord } from '../types'

const QWEN25_VL_7B_SHOWCASE: CustomShowcaseRecord = {
  id: 'qwen2-5-vl-7b',
  repoIds: ['Qwen/Qwen2.5-VL-7B-Instruct', 'Qwen/Qwen2.5-VL-3B-Instruct'],
  mode: 'polish',
  family: 'multimodal',
  subfamilyId: 'multimodal.spatial_merger_vlm',
  archetypeId: 'vlm_dual_tower',
  displayName: 'Qwen2.5-VL-7B (Dynamic NaViT + 2x2 Merger + M-RoPE)',
  paperOrFamily: 'Alibaba Qwen2.5-VL',
  architectureSummary:
    'Dynamic-resolution 32-layer ViT using 2x14x14 Conv3D patchification, 112px local windows + 4 global layers, a 2x2 spatial MLP merger (4:1 compression), and Qwen2.5 28-layer LLM with M-RoPE [16,24,24].',
  distinctiveMechanisms: [
    'Dynamic-resolution ViT avoids fixed crops via native 2D/3D RoPE and local-window + global blocks',
    '2x2 Spatial Merger concatenates 4 adjacent patch tokens before projecting 5,120 -> 3,584',
    'Multimodal M-RoPE aligns (temporal, height, width) coords across interleaved image/video/text tokens',
  ],
  accentColor: '#b36b58',
  liveExplanationFocus:
    'Walks dual-tower flow from Conv3D patchify & windowed ViT across the 4:1 Spatial Merger into M-RoPE text fusion.',
}

export default QWEN25_VL_7B_SHOWCASE
