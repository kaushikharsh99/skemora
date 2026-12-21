import { type ArchSpec } from '../spec'
import { buildComposableWalkthroughSteps } from '../domains/composableRenderer'
import { resolveMaskMode, type MaskMode, type TensorRole } from './tensorScene'
import type { DetailPreset, DiagramLayout, SemanticNode } from './types'
import { runBlockWalkthroughStepsForRole } from '../../modular/blocks'

export interface WalkthroughTokenPill {
  label: string
  role: TensorRole | 'dim'
}

export interface WalkthroughTensorEvidence {
  name: string
  shape: number[] | null
  dtype: string | null
  numel: number | null
  verified: boolean
}

export interface WalkthroughStep {
  id: string
  phase: string
  title: string
  nodeId?: string
  component: 'vision' | 'projector' | 'text' | 'head' | 'io'
  summary: string
  formula: string
  inputShape: string
  outputShape: string
  pills: WalkthroughTokenPill[]
  tensors: WalkthroughTensorEvidence[]
  flopsPerToken: number | null
  kvCacheBytesPerToken: number | null
  maskMode?: MaskMode
  previewMatrix?: {
    name: string
    values: number[][]
    rowLabels?: string[]
    columnLabels?: string[]
    probability?: boolean
    formula: string
  }
}

function collectTreeNodes(node: SemanticNode | null | undefined): SemanticNode[] {
  if (!node) return []
  const out: SemanticNode[] = [node]
  for (const child of node.children ?? []) {
    out.push(...collectTreeNodes(child))
  }
  return out
}

function collectEvidence(nodes: SemanticNode[], kinds: string[]): WalkthroughTensorEvidence[] {
  const seen = new Set<string>()
  const out: WalkthroughTensorEvidence[] = []
  const kindSet = new Set(kinds)
  for (const node of nodes) {
    if (!kindSet.has(node.kind)) continue
    for (const ref of node.tensors ?? []) {
      if (seen.has(ref.name)) continue
      seen.add(ref.name)
      out.push({
        name: ref.name,
        shape: ref.shape ?? null,
        dtype: ref.dtype ?? null,
        numel: ref.numel ?? null,
        verified: Boolean(ref.shape),
      })
    }
  }
  return out.slice(0, 10)
}

function buildPreviewMatrix(
  kind: 'mask' | 'embed' | 'norm' | 'ffn' | 'merger' | 'head',
  maskMode: MaskMode = 'causal',
  spec?: ArchSpec | null,
): WalkthroughStep['previewMatrix'] {
  const size = 6
  const labels = Array.from({ length: size }, (_, i) => `t${i}`)
  if (kind === 'mask') {
    const values = Array.from({ length: size }, (_, r) =>
      Array.from({ length: size }, (_, c) => {
        if (maskMode === 'causal' && c > r) return -Infinity
        if (maskMode === 'sliding_window' && (c > r || r - c > 2)) return -Infinity
        if (maskMode === 'windowed_vision' && Math.floor(r / 3) !== Math.floor(c / 3)) return -Infinity
        if (maskMode === 'prefix_bidirectional' && !(r < 2 && c < 2) && c > r) return -Infinity
        return Number(((size - Math.abs(r - c)) / size - 0.15).toFixed(3))
      }),
    )
    const formulaMap: Record<MaskMode, string> = {
      causal: 'softmax((Q · Kᵀ) / √d_k + M_causal) · V, where M[i, j] = −∞ for j > i',
      sliding_window: 'softmax((Q · Kᵀ) / √d_k + M_swa) · V, window W = ' + (spec?.attention?.sliding_window ?? 'W'),
      bidirectional: 'softmax((Q · Kᵀ) / √d_k) · V — Full bidirectional patch attention (no causal mask)',
      windowed_vision: 'softmax((Q · Kᵀ) / √d_k + M_window) · V — Block-diagonal window attention',
      prefix_bidirectional: 'Image prefix [0..P) bidirectional + text tokens causal',
      cross_attention: 'softmax((Q_text · K_visᵀ) / √d_k) · V_vis — Full cross-attention over vision keys',
    }
    return {
      name: `Attention Score Geometry (${maskMode.replace(/_/g, ' ')})`,
      values,
      rowLabels: labels,
      columnLabels: maskMode === 'cross_attention' ? labels.map((_, i) => `v${i}`) : labels,
      formula: formulaMap[maskMode],
    }
  }
  if (kind === 'norm') {
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => Number((Math.sin((r + 1) * (c + 0.7)) * 0.85).toFixed(3))),
    )
    return {
      name: spec?.norm_type === 'rmsnorm' ? 'RMSNorm Output Slice [4 × 6]' : 'LayerNorm Output Slice [4 × 6]',
      values,
      rowLabels: ['t0', 't1', 't2', 't3'],
      columnLabels: ['c0', 'c1', 'c2', 'c3', 'c4', 'c5'],
      formula:
        spec?.norm_type === 'rmsnorm'
          ? 'y = (x / √(mean(x²) + ε)) ⊙ γ'
          : 'y = ((x − μ) / √(σ² + ε)) ⊙ γ + β',
    }
  }
  if (kind === 'merger') {
    const m = spec?.projector?.spatial_merge_size ?? 2
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => Number((Math.cos(r * 1.1 - c * 0.6) * 0.72).toFixed(3))),
    )
    return {
      name: `Spatial Merger / Projector Slice (${m}×${m} → D_llm)`,
      values,
      rowLabels: ['p0', 'p1', 'p2', 'p3'],
      columnLabels: ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'],
      formula: `Reshape [N_p, D_v] → [N_p / ${m * m}, ${m * m}·D_v] → Linear/MLP → [N_merged, D_llm]`,
    }
  }
  if (kind === 'ffn') {
    const values = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 6 }, (_, c) => {
        const raw = Math.sin(r * 1.4 + c * 0.9)
        const act = (spec?.activation ?? '').toLowerCase()
        const activated =
          spec?.is_gated_mlp !== false
            ? act.includes('gelu')
              ? raw * 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (raw + 0.044715 * raw * raw * raw)))
              : raw / (1 + Math.exp(-raw))
            : Math.max(0, raw)
        return Number(activated.toFixed(3))
      }),
    )
    return {
      name: spec?.moe ? 'MoE Routed Activation Slice' : 'FFN Intermediate Activation Slice',
      values,
      rowLabels: ['t0', 't1', 't2', 't3'],
      columnLabels: ['i0', 'i1', 'i2', 'i3', 'i4', 'i5'],
      formula:
        spec?.is_gated_mlp === false
          ? 'FFN(x) = W_fc2 · act(W_fc1 · x)'
          : (spec?.activation ?? '').toLowerCase().includes('gelu')
            ? 'GeGLU(x) = (GELU(x · W_gateᵀ) ⊙ (x · W_upᵀ)) · W_downᵀ'
            : 'SwiGLU(x) = (SiLU(x · W_gateᵀ) ⊙ (x · W_upᵀ)) · W_downᵀ',
    }
  }
  if (kind === 'head') {
    const raw = [1.4, 2.9, 0.8, 4.1, 1.9, 0.4]
    const peak = Math.max(...raw)
    const exp = raw.map(v => Math.exp(v - peak))
    const sum = exp.reduce((a, b) => a + b, 0)
    const probs = exp.map(v => Number((v / sum).toFixed(4)))
    const isEncHead = spec?.modality === 'encoder_only' && spec.encoder_head_type !== 'masked_lm'
    return {
      name: isEncHead
        ? spec.encoder_head_type === 'classifier'
          ? 'Classification Output Score Slice'
          : 'Pooled Sequence Embedding Slice'
        : 'Next-Token Output Distribution Slice',
      values: [probs],
      rowLabels: [isEncHead ? 'pooled' : 'pos S-1'],
      columnLabels: isEncHead ? ['c0', 'c1', 'c2', 'c3', 'c4', 'c5'] : ['v0', 'v1', 'v2', 'v3*', 'v4', 'v5'],
      probability: true,
      formula: isEncHead
        ? spec.encoder_head_type === 'classifier'
          ? 'logits = W_cls · Pool(h_final)'
          : 'z = Pool(h_final)'
        : 'P(w_t | w_<t) = softmax(Norm(h) · W_headᵀ)',
    }
  }
  const values = Array.from({ length: 4 }, (_, r) =>
    Array.from({ length: 6 }, (_, c) => Number(Math.sin((r + 0.5) * (c + 1) * 0.55).toFixed(3))),
  )
  return {
    name: 'Embedding Tensor Slice [4 × 6]',
    values,
    rowLabels: ['t0', 't1', 't2', 't3'],
    columnLabels: ['d0', 'd1', 'd2', 'd3', 'd4', 'd5'],
    formula: 'X_0 = E[token_id] (+ P_pos if learned absolute)',
  }
}

function usesRope(spec: ArchSpec, layer: number): boolean {
  return spec.positional === 'rope' && spec.rope_layers?.[layer] !== false
}

/** Builds guided interactive tour walkthrough steps for a model architecture. */
export function getWalkthroughSteps(
  spec: ArchSpec,
  tree?: SemanticNode | null,
  _layout?: DiagramLayout | null,
  _preset: DetailPreset = 2,
  selectedLayer = 0,
  selectedVisionLayer = 0,
): WalkthroughStep[] {
  const nodes = collectTreeNodes(tree)
  const findNodeId = (kinds: string[]) => nodes.find(n => kinds.includes(n.kind))?.id
  const steps: WalkthroughStep[] = []
  const H = spec.hidden_size
  const V = spec.vocab_size
  const Hq = spec.attention?.num_heads ?? 1
  const Hkv = spec.attention?.num_kv_heads ?? Hq
  const headDim = spec.attention?.head_dim ?? Math.floor(H / Math.max(1, Hq))
  const kvBytes = spec.kv_cache_per_token_bytes ?? 0

  if (spec.modality === 'vision' || spec.modality === 'vlm' || (spec.modality === 'encoder_decoder' && spec.vision)) {
    const vis = spec.vision
    const visMask: MaskMode =
      vis?.attention?.attention_mode === 'windowed_plus_full' &&
      !(vis.attention.fullatt_block_indexes ?? []).includes(selectedVisionLayer)
        ? 'windowed_vision'
        : 'bidirectional'
    const visSteps = runBlockWalkthroughStepsForRole(
      'vision',
      { spec, layerIdx: selectedVisionLayer, role: 'vision' },
      {
        spec,
        layerIdx: selectedLayer,
        visionLayerIdx: selectedVisionLayer,
        isEncoder: false,
        activeMask: visMask,
        visionMaskMode: visMask,
        hasRope: false,
        attnFlops: null,
        kvBytes: null,
        visionPatchNodeId: findNodeId(['patch_embed', 'image_input']),
        visionAttnNodeId: findNodeId(['vision_attention']),
        visionFfnNodeId: findNodeId(['vision_ffn']),
        attnTensors: [],
        ffnTensors: [],
        visionPatchTensors: collectEvidence(nodes, ['patch_embed', 'vision_cls_reg', 'vision_pos_embed']),
        visionAttnTensors: collectEvidence(nodes, ['vision_attention', 'vision_qkv_fused', 'vision_q_proj', 'vision_k_proj', 'vision_v_proj', 'vision_o_proj']),
        visionFfnTensors: collectEvidence(nodes, ['vision_ffn', 'vision_fc1', 'vision_fc2', 'vision_gate_proj', 'vision_up_proj', 'vision_down_proj']),
        visionPatchPreviewMatrix: buildPreviewMatrix('embed', visMask, spec),
        visionAttnPreviewMatrix: buildPreviewMatrix('mask', visMask, spec),
        visionFfnPreviewMatrix: buildPreviewMatrix('ffn', visMask, spec),
      },
    )
    if (visSteps) steps.push(...visSteps)
  }

  if (spec.projector && (spec.modality === 'vlm' || spec.modality === 'encoder_decoder')) {
    const projSteps = runBlockWalkthroughStepsForRole(
      'projector',
      { spec, layerIdx: selectedLayer },
      {
        spec,
        layerIdx: selectedLayer,
        isEncoder: false,
        activeMask: 'bidirectional',
        hasRope: false,
        attnFlops: null,
        kvBytes: null,
        projectorNodeId: findNodeId(['projector', 'spatial_merge', 'pixel_unshuffle', 'avg_pool_2d']),
        attnTensors: [],
        ffnTensors: [],
        projectorTensors: collectEvidence(nodes, ['projector', 'spatial_merge', 'pixel_unshuffle', 'avg_pool_2d']),
        projectorPreviewMatrix: buildPreviewMatrix('merger', 'bidirectional', spec),
      },
    )
    if (projSteps) steps.push(...projSteps)
  }

  if (spec.modality === 'structural' && spec.structural) {
    const st = spec.structural
    const topComps = st.root.children
      .slice(0, 6)
      .map(c => `${c.name} (${c.tensorCount} tensors)`)
      .join(', ')
    const sourceTitle = st.pipelineClass || (st.sourceKind === 'hf_diffusers' ? 'Diffusers Pipeline' : st.sourceKind === 'local_safetensors' ? 'Local SafeTensors' : 'SafeTensors Architecture')
    steps.push({
      id: 'tour_structural_overview',
      phase: st.sourceKind === 'hf_diffusers' ? 'Diffusers Pipeline' : 'Structural Architecture',
      title: `${sourceTitle} (${st.componentNames.length} component${st.componentNames.length === 1 ? '' : 's'})`,
      nodeId: nodes[0]?.id,
      component: 'io',
      summary: `Discovered ${st.tensorCount.toLocaleString()} verified SafeTensors directly from checkpoint headers: ${topComps || st.componentNames.join(', ')}.`,
      formula: `Total Params = ${(spec.total_params / 1e6).toFixed(1)}M across ${st.componentNames.length} component(s)`,
      inputShape: `${st.componentNames.length} component tree(s)`,
      outputShape: `${st.tensorCount.toLocaleString()} verified tensors`,
      pills: [
        { label: `${st.componentNames.length} components`, role: 'dim' },
        { label: `${st.tensorCount.toLocaleString()} tensors`, role: 'weights' },
        { label: 'SafeTensors Verified', role: 'aggregate' },
      ],
      tensors: [],
      flopsPerToken: null,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('embed', 'bidirectional', spec),
    })
    if (spec.subfamilyGraph) {
      steps.push(...buildComposableWalkthroughSteps(spec))
    }
    return steps
  }

  if (spec.subfamilyGraph) {
    return buildComposableWalkthroughSteps(spec)
  }

  if (spec.modality === 'llm' || spec.modality === 'encoder_only' || spec.modality === 'encoder_decoder' || spec.modality === 'vlm') {
    const isEncoder = spec.modality === 'encoder_only'
    const isSeq2Seq = spec.modality === 'encoder_decoder'
    if (isSeq2Seq && spec.encoder_decoder) {
      const ed = spec.encoder_decoder
      steps.push({
        id: 'tour_seq2seq_encoder',
        phase: `Encoder Stack (${ed.encoder_layers} layers)`,
        title: `Bidirectional Encoder Memory (d_model=${ed.encoder_hidden_size})`,
        nodeId: nodes.find(n => n.id === 'enc_layers_container' || n.id === 'enc_final_norm')?.id,
        component: 'text',
        summary: `Processes source sequence bidirectionally across ${ed.encoder_layers} encoder blocks (${ed.encoder_heads} heads, FFN=${ed.encoder_intermediate_size}) to produce memory H_enc for decoder cross-attention.`,
        formula: `H_enc = EncNorm(EncoderBlocks(X_src)) ∈ ℝ^{B × S_enc × ${ed.encoder_hidden_size}}`,
        inputShape: `[B, S_enc, ${ed.encoder_hidden_size}]`,
        outputShape: `[B, S_enc, ${ed.encoder_hidden_size}]`,
        pills: [
          { label: `${ed.encoder_layers} Enc Layers`, role: 'dim' },
          { label: 'Bidirectional', role: 'aggregate' },
          { label: ed.chronos ? 'Time-Series Patch' : 'Cross-Attn Memory', role: 'adapter' },
        ],
        tensors: collectEvidence(nodes, ['enc_layers_container', 'enc_final_norm']),
        flopsPerToken:
          ed.encoder_layers *
          (2 * ed.encoder_hidden_size * (2 * ed.encoder_heads + 2 * ed.encoder_kv_heads) * Math.floor(ed.encoder_hidden_size / Math.max(1, ed.encoder_heads)) +
            (spec.is_gated_mlp !== false ? 6 : 4) * ed.encoder_hidden_size * ed.encoder_intermediate_size),
        kvCacheBytesPerToken: 0,
        maskMode: 'bidirectional',
        previewMatrix: buildPreviewMatrix('mask', 'bidirectional', spec),
      })
    }
    const isCrossLayer =
      spec.modality === 'vlm' &&
      spec.fusion?.strategy === 'cross_attention' &&
      spec.fusion.cross_attention_layers.includes(selectedLayer)
    const activeMask = resolveMaskMode(
      spec,
      isCrossLayer
        ? { kind: 'cross_attention', is_causal: false, component: 'text' }
        : { kind: 'attention', is_causal: true, component: 'text' },
      {
        preset: 3,
        expandedIds: new Set(),
        collapsedIds: new Set(),
        selectedLayer,
        selectedNodeId: null,
        focusedNodeId: null,
      },
    )

    steps.push({
      id: 'tour_text_embed',
      phase: spec.modality === 'vlm' ? 'Text & Fusion' : 'Input Embeddings',
      title: spec.modality === 'vlm' ? 'Token Embeddings & Multimodal Fusion' : 'Token Embeddings',
      nodeId: findNodeId(['mm_fusion', 'embedding']),
      component: 'io',
      summary:
        spec.modality === 'vlm'
          ? spec.fusion?.strategy === 'cross_attention'
            ? `Text tokens [B, S_t] embed into [B, S_t, ${H}]; vision features remain on a dedicated cross-attention bus.`
            : `Text token embeddings [B, S_t, ${H}] merge with projected visual tokens at <image> slots → [B, S_total, ${H}].`
          : `Lookup vocabulary table of size V=${V?.toLocaleString() ?? 'unknown'} into residual stream width H=${H}.`,
      formula:
        spec.modality === 'vlm' && spec.fusion?.strategy === 'token_concat'
          ? `X_mm = scatter(E[ids], <image> ← Z_vis_proj) ∈ ℝ^{B × S_total × ${H}}`
          : `X_0 = E[token_ids]${spec.positional === 'learned' ? ' + P_pos' : ''} ∈ ℝ^{B × S × ${H}}`,
      inputShape: `[B, S] (int64 IDs)`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: `V=${V ? V.toLocaleString() : '—'}`, role: 'dim' },
        { label: `H=${H}`, role: 'dim' },
        { label: 'Embed Table', role: 'weights' },
        ...(spec.modality === 'vlm' ? [{ label: spec.fusion?.strategy ?? 'fusion', role: 'adapter' as const }] : []),
      ],
      tensors: collectEvidence(nodes, ['embedding', 'pos_embedding', 'mm_fusion']),
      flopsPerToken: 0,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('embed', activeMask, spec),
    })

    steps.push({
      id: 'tour_norm',
      phase: `${isEncoder ? 'Encoder' : 'Decoder'} Layer ${selectedLayer}`,
      title: `Normalization (${spec.norm_type.toUpperCase()} · ${spec.norm_mode} mode)`,
      nodeId: findNodeId(['norm_1']),
      component: 'text',
      summary:
        spec.norm_mode === 'sandwich'
          ? `4-norm sandwich layer (Pre-Attn, Post-Attn, Pre-FFN, Post-FFN) stabilizes deep residual magnitude across H=${H}.`
          : `${spec.norm_mode}-norm ${spec.norm_type} standardizes each token vector across H=${H} before projection.`,
      formula:
        spec.norm_type === 'rmsnorm'
          ? `RMSNorm(x) = (x / √(mean(x²) + ε)) ⊙ γ`
          : `LayerNorm(x) = ((x − μ) / √(σ² + ε)) ⊙ γ + β`,
      inputShape: `[B, S, ${H}]`,
      outputShape: `[B, S, ${H}]`,
      pills: [
        { label: spec.norm_type, role: 'aggregate' },
        { label: `${spec.norm_mode} norm`, role: 'dim' },
        { label: `H=${H}`, role: 'dim' },
      ],
      tensors: collectEvidence(nodes, ['norm_1', 'post_attn_norm', 'norm_2', 'post_ffn_norm']),
      flopsPerToken: 4 * H,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('norm', activeMask, spec),
    })

    const mla = spec.attention?.mla
    const attnFlops = mla
      ? (mla.q_lora_rank
          ? 2 * H * mla.q_lora_rank + 2 * mla.q_lora_rank * Hq * (mla.qk_nope_head_dim + mla.qk_rope_head_dim)
          : 2 * H * Hq * (mla.qk_nope_head_dim + mla.qk_rope_head_dim)) +
        2 * H * (mla.kv_lora_rank + mla.qk_rope_head_dim) +
        2 * mla.kv_lora_rank * Hq * (mla.qk_nope_head_dim + mla.v_head_dim) +
        2 * Hq * mla.v_head_dim * H
      : 2 * H * (Hq * headDim + 2 * Hkv * headDim + Hq * headDim)

    const crossNodes = isCrossLayer
      ? nodes.filter(n => n.kind === 'cross_attention' || n.kind === 'cross_gate' || n.id.includes('cross_'))
      : nodes

    const mlaSteps = runBlockWalkthroughStepsForRole(
      'attention',
      { spec, layerIdx: selectedLayer },
      {
        spec,
        layerIdx: selectedLayer,
        isEncoder,
        activeMask,
        hasRope: usesRope(spec, selectedLayer),
        attnFlops,
        kvBytes,
        attnNodeId: findNodeId(isCrossLayer ? ['cross_attention'] : ['attention']),
        attnTensors: collectEvidence(
          crossNodes,
          isCrossLayer
            ? ['cross_attention', 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm', 'cross_gate']
            : [
                'attention',
                'q_proj',
                'k_proj',
                'v_proj',
                'qkv_fused',
                'q_norm',
                'k_norm',
                'qk_norm',
                'o_proj',
                'q_a_proj',
                'q_b_proj',
                'kv_a_proj',
                'kv_b_proj',
              ],
        ),
        ffnTensors: [],
        previewMatrix: buildPreviewMatrix('mask', activeMask, spec),
      },
    )
    if (mlaSteps) {
      steps.push(...mlaSteps)
    }

    if (isSeq2Seq && spec.encoder_decoder) {
      const ed = spec.encoder_decoder
      steps.push({
        id: 'tour_seq2seq_cross_attn',
        phase: `Decoder Layer ${selectedLayer}`,
        title: `Encoder-Decoder Cross-Attention (${ed.decoder_heads} heads)`,
        nodeId: findNodeId(['cross_attention']),
        component: 'text',
        summary: `Decoder queries Q_dec [${ed.decoder_heads} × ${headDim}] attend bidirectionally over static encoder memory keys K_enc and values V_enc (${ed.encoder_hidden_size}d).`,
        formula: `CrossAttn(Q_dec, K_enc, V_enc) = softmax((Q_dec · K_encᵀ)/√${headDim}) · V_enc`,
        inputShape: `[B, S_dec, ${ed.decoder_hidden_size}] + H_enc [B, S_enc, ${ed.encoder_hidden_size}]`,
        outputShape: `[B, S_dec, ${ed.decoder_hidden_size}]`,
        pills: [
          { label: `H_q=${ed.decoder_heads}`, role: 'dim' },
          { label: `H_kv=${ed.decoder_kv_heads}`, role: 'dim' },
          { label: 'Cross-Attention', role: 'adapter' },
          { label: 'No causal mask', role: 'aggregate' },
        ],
        tensors: collectEvidence(nodes, ['cross_attention', 'cross_attn', 'q_proj', 'k_proj', 'v_proj', 'o_proj']),
        flopsPerToken: 2 * ed.decoder_hidden_size * ed.decoder_heads * headDim + 4 * ed.encoder_hidden_size * ed.decoder_kv_heads * headDim + 2 * ed.decoder_heads * headDim * ed.decoder_hidden_size,
        kvCacheBytesPerToken: 0,
        maskMode: 'cross_attention',
        previewMatrix: buildPreviewMatrix('mask', 'cross_attention', spec),
      })
    }

    const ffnTensors = collectEvidence(nodes, ['ffn', 'gate_proj', 'up_proj', 'gate_up_fused', 'down_proj', 'fc1', 'fc2', 'moe', 'moe_router', 'moe_expert', 'moe_shared'])
    const moeSteps = runBlockWalkthroughStepsForRole(
      'ffn',
      { spec, layerIdx: selectedLayer },
      {
        spec,
        layerIdx: selectedLayer,
        isEncoder,
        activeMask,
        hasRope: usesRope(spec, selectedLayer),
        attnFlops: null,
        kvBytes: null,
        ffnNodeId: findNodeId(['moe', 'ffn']),
        attnTensors: [],
        ffnTensors,
        previewMatrix: buildPreviewMatrix('ffn', activeMask, spec),
      },
    )
    if (moeSteps) {
      steps.push(...moeSteps)
    }

    if (isEncoder && spec.encoder_head_type !== 'masked_lm') {
      const isCls = spec.encoder_head_type === 'classifier'
      const nl = spec.num_labels ?? 2
      steps.push({
        id: 'tour_output',
        phase: 'Encoder Output',
        title: isCls ? 'Classification / Reranker Head' : 'Sequence Pooling & Contextual Output',
        nodeId: findNodeId(['lm_head', 'final_norm']),
        component: 'head',
        summary: isCls
          ? `Pools contextual encoder hidden states [B, S, ${H}] and projects onto ${nl} output score${nl === 1 ? '' : 's'}.`
          : `Outputs contextualized token embeddings [B, S, ${H}] and pooled sequence vector.`,
        formula: isCls ? `logits = W_cls · Pool(h_final) ∈ ℝ^{B × ${nl}}` : `Z = Pool(h_final) ∈ ℝ^{B × ${H}}`,
        inputShape: `[B, S, ${H}]`,
        outputShape: isCls ? `[B, ${nl}]` : `[B, S, ${H}]`,
        pills: [
          { label: isCls ? `${nl} labels` : `H=${H}`, role: 'dim' },
          { label: isCls ? 'Classifier' : 'Pooler', role: 'weights' },
        ],
        tensors: collectEvidence(nodes, ['final_norm', 'lm_head', 'encoder_pooler']),
        flopsPerToken: isCls ? 2 * H * nl : null,
        kvCacheBytesPerToken: 0,
        previewMatrix: buildPreviewMatrix('head', activeMask, spec),
      })
    } else {
      steps.push({
        id: 'tour_output',
        phase: 'Output Head',
        title: isEncoder
          ? `Masked LM Head${spec.tied_embeddings ? ' (Weight-Tied)' : ''}`
          : `Final Norm & LM Head${spec.tied_embeddings ? ' (Weight-Tied)' : ''}`,
        nodeId: findNodeId(['lm_head', 'final_norm']),
        component: 'head',
        summary: spec.tied_embeddings
          ? `Normalizes final hidden state [B, S, ${H}] and multiplies by transposed token embeddings Eᵀ (0 unique head parameters).`
          : `Normalizes final hidden state [B, S, ${H}] and projects onto vocabulary V=${V?.toLocaleString() ?? 'unknown'} via independent lm_head.`,
        formula: `logits = Norm_final(h) · ${spec.tied_embeddings ? 'Eᵀ' : 'W_headᵀ'} ∈ ℝ^{B × S × ${V ?? 'V'}}`,
        inputShape: `[B, S, ${H}]`,
        outputShape: `[B, S, ${V ?? 'V'}]`,
        pills: [
          { label: `V=${V ? V.toLocaleString() : '—'}`, role: 'dim' },
          { label: spec.tied_embeddings ? 'Tied (0 unique params)' : 'Untied W_head', role: 'weights' },
        ],
        tensors: collectEvidence(nodes, ['final_norm', 'lm_head']),
        flopsPerToken: V ? 2 * H * V : null,
        kvCacheBytesPerToken: 0,
        previewMatrix: buildPreviewMatrix('head', activeMask, spec),
      })
    }
  } else {
    const vis = spec.vision
    const Dv = vis?.hidden_size ?? H
    steps.push({
      id: 'tour_vision_head',
      phase: 'Vision Output',
      title: `Post-Norm & Vision Head (${vis?.head_type ?? 'pooler'})`,
      nodeId: findNodeId(['vision_head', 'vision_post_norm']),
      component: 'head',
      summary: `Applies final normalization over [B, N_tok, ${Dv}] and outputs ${vis?.head_type === 'classifier' ? `${vis.num_labels ?? 'K'} class logits` : vis?.head_type === 'projection' ? `${vis.projection_dim ?? Dv}-d contrastive embedding` : 'pooled visual features'}.`,
      formula: `out = Head(Norm_post(h_vis))`,
      inputShape: `[B, N_tok, ${Dv}]`,
      outputShape: vis?.head_type === 'classifier' && vis?.num_labels ? `[B, ${vis.num_labels}]` : `[B, ${vis?.projection_dim ?? Dv}]`,
      pills: [
        { label: vis?.head_type ?? 'pooler', role: 'vision' },
        { label: `D_v=${Dv}`, role: 'dim' },
      ],
      tensors: collectEvidence(nodes, ['vision_post_norm', 'vision_head']),
      flopsPerToken: null,
      kvCacheBytesPerToken: 0,
      previewMatrix: buildPreviewMatrix('head', 'bidirectional', spec),
    })
  }

  return steps
}
