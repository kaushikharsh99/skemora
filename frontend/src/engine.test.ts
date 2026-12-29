import { describe, it, expect, afterEach, vi } from 'vitest'
import { parseConfig, isLayerMoe, verifySpecAgainstTensors, QK_NORM_MODEL_TYPES } from './engine/spec'
import { renderModel } from './engine/render/block'
import { mapTensor } from './graph/mapping'
import { buildSemanticTree } from './engine/semantic/tree'
import type { SemanticNode } from './engine/semantic/types'

function flattenTree(node: SemanticNode): SemanticNode[] {
  return [node, ...(node.children ? node.children.flatMap(flattenTree) : [])]
}
import { fetchShardHeader, fetchInventory, clearTensorCache, indexTensors } from './graph/tensors'
import { fetchArchSpec, fetchModelInventory, clearApiCache, HuggingFaceApiError, generateDiagramSvg } from './shared/api/api'
import { annotate } from './graph/mapping'
import type { TensorInfo } from './graph/types'
import qwen4Config from '../../tests/fixtures/qwen4_config.json'
import { buildVisionPatches } from './engine/semantic/flowSimulation'
import vitConfig from '../../tests/fixtures/vit_base.json'
import mllamaConfig from '../../tests/fixtures/llama3_2_11b_vision.json'
import qwen3VlMoeConfig from '../../tests/fixtures/qwen3_vl_moe.json'

// Sample Qwen fixture
const qwenFixture = {
  architectures: ['Qwen2ForCausalLM'],
  model_type: 'qwen2',
  hidden_size: 1024,
  num_hidden_layers: 24,
  num_attention_heads: 16,
  num_key_value_heads: 8,
  intermediate_size: 2816,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
  rope_theta: 1000000.0,
}

const moeFixture = {
  architectures: ['Qwen3MoeForCausalLM'],
  model_type: 'qwen3_moe',
  hidden_size: 2048,
  num_hidden_layers: 28,
  num_attention_heads: 16,
  num_key_value_heads: 4,
  intermediate_size: 5632,
  num_experts: 64,
  num_experts_per_tok: 4,
  vocab_size: 151936,
  max_position_embeddings: 32768,
  hidden_act: 'silu',
}

describe('TypeScript engine validation', () => {
  afterEach(() => {
    clearApiCache()
    clearTensorCache()
    vi.restoreAllMocks()
  })

  it('parses dense config and estimates parameters', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    expect(spec.hidden_size).toBe(1024)
    expect(spec.num_layers).toBe(24)
    expect(spec.attention.kind).toBe('GQA')
    expect(spec.total_params).toBeGreaterThan(100_000_000)
    expect(spec.is_moe).toBe(false)
    expect(spec.modality).toBe('llm')
  })

  it('parses MoE config with active params < total params', () => {
    const spec = parseConfig(moeFixture, 'moe-test')
    expect(spec.moe).not.toBeNull()
    expect(spec.moe?.num_experts).toBe(64)
    expect(spec.total_params).toBeGreaterThan(spec.active_params)
  })

  it('parses Qwen3-VL-MoE config with accurate modality and parameter estimates', () => {
    const spec = parseConfig(qwen3VlMoeConfig, 'qwen3-vl-moe')
    expect(spec.modality).toBe('vlm')
    expect(spec.num_layers).toBe(48)
    expect(spec.attention.qk_norm).toBe(true)
    expect(spec.vision?.num_layers).toBe(27)
    expect(spec.vision?.attention.qkv_fused).toBe(true)
    expect(spec.active_params).toBe(3_796_885_232)
    expect(spec.total_params).toBe(30_975_975_152)
    expect(spec.fusion).toMatchObject({
      strategy: 'token_concat',
      mrope_section: [24, 20, 20],
      image_token_index: 151655,
    })
  })

  it('renders colorful Raschka architecture diagram SVG', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    const svg = renderModel(spec)
    expect(svg).toContain('<svg')
    expect(svg).toContain('skemora-1d5bd6') // cobalt blue weight accent
    expect(svg).toContain('FeedForward')
  })

  it('maps tensor names to modules correctly', () => {
    expect(mapTensor('model.embed_tokens.weight')[1]).toBe('embedding')
    expect(mapTensor('model.layers.0.self_attn.q_proj.weight')[1]).toBe('q_proj')
    expect(mapTensor('model.layers.3.mlp.experts.17.gate_proj.weight')[1]).toBe('moe_expert_gate')
    expect(mapTensor('lm_head.weight')[1]).toBe('lm_head')
  })

  it('builds canonical semantic tree structure across detail levels', () => {
    const spec = parseConfig(qwenFixture, 'qwen-test')
    const nodes = flattenTree(buildSemanticTree(spec, [], 0, 0))
    const ids = nodes.map(n => n.id)
    expect(ids).toContain('embed_tokens')
    expect(ids).toContain('layer_0_block')
    expect(ids).toContain('final_norm')
    expect(ids).toContain('lm_head')
    // Zero fabrication: config-only nodes must NOT claim verified params
    expect(nodes.find(n => n.id === 'embed_tokens')?.verified_params).toBeNull()
    expect(ids).toContain('layer_0_norm1')
    expect(ids).toContain('layer_0_attention')
    expect(ids).toContain('layer_0_res1')
    expect(ids).toContain('layer_0_norm2')
    expect(ids).toContain('layer_0_ffn')
    expect(ids).toContain('layer_0_res2')
    expect(ids).toContain('layer_0_q_proj')
    expect(ids).toContain('layer_0_rope')
    expect(ids).toContain('layer_0_attn_scores')
    expect(ids).toContain('layer_0_softmax')
    expect(ids).toContain('layer_0_gate_proj')
    expect(ids).toContain('layer_0_act')
    expect(ids).toContain('layer_0_hadamard')
    expect(ids).toContain('layer_0_down_proj')
  })

  it('fixes LLM spec accuracy bugs (QK-Norm, tie_word_embeddings, norms, bias, MoE, MLA, KV-cache)', () => {
    // 1. Qwen2.5 does NOT have QK-Norm
    expect(QK_NORM_MODEL_TYPES.has('qwen2_5')).toBe(false)
    expect(QK_NORM_MODEL_TYPES.has('qwen2.5')).toBe(false)
    const qwen25 = parseConfig({ ...qwenFixture, model_type: 'qwen2_5' }, 'qwen2.5')
    expect(qwen25.attention.qk_norm).toBe(false)
    // Qwen2 biases Q/K/V only, NOT o_proj
    expect(qwen25.attention.attention_bias).toBe(true)
    expect(qwen25.attention.o_proj_bias).toBe(false)
    // tie_word_embeddings defaults to true when omitted
    expect(qwen25.tied_embeddings).toBe(true)

    // 2. OLMo2 uses post-norm and full-proj QK-norm [num_heads * head_dim]
    const olmo2 = parseConfig({
      model_type: 'olmo2',
      hidden_size: 4096,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 32,
      intermediate_size: 11008,
      vocab_size: 100352,
      tie_word_embeddings: false,
      rope_theta: 500000,
    }, 'olmo2')
    expect(olmo2.norm_mode).toBe('post')
    expect(olmo2.attention.qk_norm).toBe(true)
    expect(olmo2.attention.qk_norm_per_head).toBe(false)
    expect(olmo2.tied_embeddings).toBe(false)

    // 3. Gemma 2/3 sandwich norm (4 norms/layer) + sliding window note
    const gemma2 = parseConfig({
      model_type: 'gemma2',
      hidden_size: 2304,
      num_hidden_layers: 26,
      num_attention_heads: 8,
      num_key_value_heads: 4,
      head_dim: 256,
      intermediate_size: 9216,
      vocab_size: 256000,
      sliding_window: 4096,
      hidden_act: 'gelu_pytorch_tanh',
      rope_theta: 10000,
    }, 'gemma2-2b')
    expect(gemma2.norm_mode).toBe('sandwich')
    expect(gemma2.kv_cache_note).toContain('Sliding window 4096')
    expect(gemma2.kv_cache_dtype_assumed).toBe(true)

    // 4. layer_norm_eps (Phi/Falcon) -> layernorm + 2*h per norm
    const phi2 = parseConfig({
      model_type: 'phi',
      hidden_size: 2560,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      intermediate_size: 10240,
      vocab_size: 51200,
      layer_norm_eps: 1e-5,
      hidden_act: 'gelu_new',
      parallel_attn: true,
    }, 'phi-2')
    expect(phi2.norm_type).toBe('layernorm')
    expect(phi2.norm_mode).toBe('parallel')
    expect(phi2.mlp_bias).toBe(true)

    // 5. MoE decoder_sparse_step, mlp_only_layers, shared_expert_intermediate_size
    const sparseMoe = parseConfig({
      model_type: 'qwen3_moe',
      hidden_size: 2048,
      num_hidden_layers: 8,
      num_attention_heads: 16,
      num_key_value_heads: 4,
      intermediate_size: 6144,
      moe_intermediate_size: 768,
      shared_expert_intermediate_size: 1536,
      num_experts: 64,
      num_experts_per_tok: 8,
      decoder_sparse_step: 2,
      mlp_only_layers: [3],
      vocab_size: 151936,
    }, 'sparse-moe')
    expect(isLayerMoe(sparseMoe, 0)).toBe(false)
    expect(isLayerMoe(sparseMoe, 1)).toBe(true)
    expect(isLayerMoe(sparseMoe, 2)).toBe(false)
    expect(isLayerMoe(sparseMoe, 3)).toBe(false) // in mlp_only_layers
    expect(sparseMoe.moe?.shared_expert_intermediate_size).toBe(1536)

    // 6. DeepSeek MLA KV-cache & topology Level 2/3 dimensions
    const ds = parseConfig({
      model_type: 'deepseek_v3',
      hidden_size: 7168,
      num_hidden_layers: 61,
      num_attention_heads: 128,
      num_key_value_heads: 128,
      q_lora_rank: 1536,
      kv_lora_rank: 512,
      qk_nope_head_dim: 128,
      qk_rope_head_dim: 64,
      v_head_dim: 128,
      first_k_dense_replace: 3,
      num_experts: 256,
      num_experts_per_tok: 8,
      n_shared_experts: 1,
      moe_intermediate_size: 2048,
      intermediate_size: 18432,
      vocab_size: 129280,
      torch_dtype: 'float8_e4m3fn',
    }, 'deepseek-v3')
    expect(ds.attention.kind).toBe('MLA')
    expect(ds.kv_cache_dtype).toBe('F8_E4M3')
    expect(ds.kv_cache_per_token_bytes).toBe(61 * (512 + 64) * 1)
    const dsNodes = flattenTree(buildSemanticTree(ds, [], 3, 0))
    const qb2 = dsNodes.find(n => n.id === 'layer_3_qb')!
    const kvb2 = dsNodes.find(n => n.id === 'layer_3_kvb')!
    const o2 = dsNodes.find(n => n.id === 'layer_3_o_proj')!
    expect(qb2.out_dim).toBe(128 * (128 + 64))
    expect(kvb2.out_dim).toBe(128 * (128 + 128))
    expect(o2.in_dim).toBe(128 * 128)

    // MLA kv_a_layernorm [512] must not eclipse kv_a_proj_with_mqa [576, 7168] shape_str
    const mlaTensors: TensorInfo[] = [
      {
        name: 'model.layers.3.self_attn.kv_a_layernorm.weight',
        shape: [512],
        dtype: 'BF16',
        numel: 512,
        bytes: 1024,
        shard: 's0.safetensors',
        layer: 3,
        module: 'attention_kv_a',
        category: 'attention',
        expert: null,
        is_verified_shape: true,
      },
      {
        name: 'model.layers.3.self_attn.kv_a_proj_with_mqa.weight',
        shape: [576, 7168],
        dtype: 'BF16',
        numel: 576 * 7168,
        bytes: 576 * 7168 * 2,
        shard: 's0.safetensors',
        layer: 3,
        module: 'attention_kv_a',
        category: 'attention',
        expert: null,
        is_verified_shape: true,
      },
    ]
    const dsVerifiedNodes = flattenTree(buildSemanticTree(ds, mlaTensors, 3, 0))
    expect(dsVerifiedNodes.find(n => n.id === 'layer_3_kva')?.shape_str).toBe('[576 × 7168]')
    expect(dsVerifiedNodes.find(n => n.id === 'layer_3_kva_norm')?.shape_str).toBe('[512]')
  })

  it('parses pure Vision encoders (ViT, CLIP, SigLIP, DINOv2) with zero fabrication', () => {
    const vit = parseConfig({
      architectures: ['ViTForImageClassification'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      image_size: 224,
      patch_size: 16,
      num_channels: 3,
      layer_norm_eps: 1e-12,
      id2label: { '0': 'cat', '1': 'dog' },
    }, 'vit-base')
    expect(vit.modality).toBe('vision')
    expect(vit.vocab_size).toBeNull()
    expect(vit.context_length).toBe(0)
    expect(vit.kv_cache_per_token_bytes).toBe(0)
    expect(vit.vision?.attention.is_causal).toBe(false)
    expect(vit.vision?.has_cls_token).toBe(true)
    expect(vit.vision?.num_patches).toBe(196)
    expect(vit.vision?.num_vision_tokens).toBe(197)
    expect(vit.vision?.head_type).toBe('classifier')

    const clipDual = parseConfig({
      architectures: ['CLIPModel'],
      model_type: 'clip',
      projection_dim: 768,
      vision_config: {
        model_type: 'clip_vision_model',
        hidden_size: 1024,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        intermediate_size: 4096,
        image_size: 224,
        patch_size: 14,
      },
      text_config: {
        model_type: 'clip_text_model',
        hidden_size: 768,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        vocab_size: 49408,
      },
    }, 'clip-vit-l14')
    expect(clipDual.modality).toBe('vision')
    expect(clipDual.vocab_size).toBeNull()
    expect(clipDual.metadata_note).toContain('Dual-encoder contrastive')
    expect(clipDual.vision?.head_type).toBe('projection')
    expect(clipDual.vision?.pre_norm).toBe(true)

    const siglip = parseConfig({
      architectures: ['SiglipVisionModel'],
      model_type: 'siglip_vision_model',
      hidden_size: 1152,
      num_hidden_layers: 27,
      num_attention_heads: 16,
      intermediate_size: 4304,
      image_size: 384,
      patch_size: 14,
    }, 'siglip-so400m')
    expect(siglip.modality).toBe('vision')
    expect(siglip.vision?.has_cls_token).toBe(false)
    expect(siglip.vision?.num_patches).toBe(27 * 27)
    expect(siglip.vision?.head_type).toBe('map_head')

    const dinov2 = parseConfig({
      architectures: ['Dinov2WithRegistersModel'],
      model_type: 'dinov2_with_registers',
      hidden_size: 1024,
      num_hidden_layers: 24,
      num_attention_heads: 16,
      image_size: 518,
      patch_size: 14,
      num_register_tokens: 4,
      layerscale_value: 1e-5,
    }, 'dinov2-large-reg')
    expect(dinov2.modality).toBe('vision')
    expect(dinov2.vision?.has_cls_token).toBe(true)
    expect(dinov2.vision?.num_register_tokens).toBe(4)
    expect(dinov2.vision?.layerscale).toBe(true)
    expect(dinov2.vision?.num_vision_tokens).toBe(1 + 4 + 37 * 37)

    // Canonical vision semantic tree never emits causal mask or lm_head
    const vgNodes = flattenTree(buildSemanticTree(vit, [], 0, 0))
    expect(vgNodes.some(n => n.id === 'lm_head')).toBe(false)
    expect(vgNodes.some(n => n.id === 'vision_layer_0_softmax_bidir')).toBe(true)
    expect(vgNodes.find(n => n.id === 'vision_layer_0_softmax_bidir')?.label).toContain('Bidirectional')
  })

  it('counts each scheduled Mllama cross-attention block once', () => {
    const config = mllamaConfig.text_config
    const withLayers = (layers: number[]) => parseConfig({
      ...mllamaConfig,
      text_config: { ...config, cross_attention_layers: layers },
    })
    const baseline = withLayers([])
    // Q and O, grouped K and V, two head norms and two gates.
    const perLayer = 2 * 4096 * 4096 + 2 * 4096 * 1024 + 2 * 128 + 2
    for (const schedule of [[3], config.cross_attention_layers]) {
      const spec = withLayers(schedule)
      expect(spec.total_params - baseline.total_params).toBe(schedule.length * perLayer)
      expect(spec.active_params - baseline.active_params).toBe(schedule.length * perLayer)
    }
    // Compare text and fusion separately from vision and projector estimates.
    const full = parseConfig(mllamaConfig)
    const visionParams = full.vision!.estimated_params + full.projector!.estimated_params
    expect(full.total_params - visionParams).toBe(10_110_703_632)
    expect(full.active_params - visionParams).toBe(10_110_703_632)
  })

  it('parses all VLM families (Qwen2.5-VL, LLaVA, Gemma 3, Llama-3.2-Vision, Pixtral, InternVL)', () => {
    const qwenVL = parseConfig({
      architectures: ['Qwen2_5_VLForConditionalGeneration'],
      model_type: 'qwen2_5_vl',
      hidden_size: 3584,
      num_hidden_layers: 28,
      num_attention_heads: 28,
      num_key_value_heads: 4,
      intermediate_size: 18944,
      vocab_size: 152064,
      rope_scaling: { mrope_section: [16, 24, 24] },
      vision_config: {
        model_type: 'qwen2_5_vl',
        hidden_size: 1280,
        depth: 32,
        num_heads: 16,
        intermediate_size: 3420,
        patch_size: 14,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        window_size: 112,
        fullatt_block_indexes: [7, 15, 23, 31],
        hidden_act: 'silu',
        out_hidden_size: 3584,
      },
    }, 'qwen2.5-vl-7b')
    expect(qwenVL.modality).toBe('vlm')
    expect(qwenVL.vision?.patch_embed_kind).toBe('conv3d')
    expect(qwenVL.vision?.image_size).toBeNull()
    expect(qwenVL.vision?.attention.attention_mode).toBe('windowed_plus_full')
    expect(qwenVL.projector?.kind).toBe('qwen_spatial_merger')
    expect(qwenVL.projector?.in_dim).toBe(1280 * 4)
    expect(qwenVL.fusion?.mrope_section).toEqual([16, 24, 24])

    const llava = parseConfig({
      architectures: ['LlavaForConditionalGeneration'],
      model_type: 'llava',
      mm_projector_type: 'mlp2x_gelu',
      vision_feature_layer: -2,
      vision_feature_select_strategy: 'default',
      vision_config: { model_type: 'clip_vision_model', hidden_size: 1024, num_hidden_layers: 24, num_attention_heads: 16, image_size: 336, patch_size: 14 },
      text_config: { model_type: 'llama', hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, intermediate_size: 11008, vocab_size: 32064 },
    }, 'llava-1.5-7b')
    expect(llava.modality).toBe('vlm')
    expect(llava.projector?.kind).toBe('mlp2x_gelu')
    expect(llava.projector?.tokens_per_image).toBe(576)

    const gemma3 = parseConfig({
      architectures: ['Gemma3ForConditionalGeneration'],
      model_type: 'gemma3',
      mm_tokens_per_image: 256,
      vision_config: { model_type: 'siglip_vision_model', hidden_size: 1152, num_hidden_layers: 27, num_attention_heads: 16, image_size: 896, patch_size: 14 },
      text_config: { model_type: 'gemma3_text', hidden_size: 2560, num_hidden_layers: 34, num_attention_heads: 8, num_key_value_heads: 4, head_dim: 256, intermediate_size: 10240, vocab_size: 262208, sliding_window: 1024 },
    }, 'gemma-3-4b')
    expect(gemma3.modality).toBe('vlm')
    expect(gemma3.norm_mode).toBe('sandwich')
    expect(gemma3.attention.qk_norm).toBe(true)
    expect(gemma3.projector?.kind).toBe('gemma3_avg_pool_proj')
    expect(gemma3.projector?.spatial_merge_size).toBe(4)
    expect(gemma3.fusion?.image_token_bidirectional).toBe(true)

    const mllama = parseConfig({
      architectures: ['MllamaForConditionalGeneration'],
      model_type: 'mllama',
      vision_config: { model_type: 'mllama_vision_model', hidden_size: 1280, num_hidden_layers: 32, num_global_layers: 8, num_attention_heads: 16, image_size: 560, patch_size: 14, intermediate_layers_indices: [3, 7, 15, 23, 30], vision_output_dim: 7680 },
      text_config: { model_type: 'mllama_text_model', hidden_size: 4096, num_hidden_layers: 40, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 128256, cross_attention_layers: [3, 8, 13, 18, 23, 28, 33, 38] },
    }, 'llama-3.2-11b-vision')
    expect(mllama.modality).toBe('vlm')
    expect(mllama.fusion?.strategy).toBe('cross_attention')
    expect(mllama.fusion?.cross_attention_layers).toContain(3)
    expect(mllama.projector?.in_dim).toBe(7680)
    const mllamaNodes = flattenTree(buildSemanticTree(mllama, [], 3, 0))
    expect(mllamaNodes.some(n => n.id === 'vision_global_layers_container')).toBe(true)
    expect(mllamaNodes.some(n => n.id === 'layer_3_cross_attention')).toBe(true)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl')).toBe(true)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_text')).toBe(true)

    const pixtral = parseConfig({
      architectures: ['Mistral3ForConditionalGeneration'],
      model_type: 'mistral3',
      spatial_merge_size: 2,
      vision_config: { model_type: 'pixtral', hidden_size: 1024, num_hidden_layers: 24, num_attention_heads: 16, image_size: 1024, patch_size: 16 },
      text_config: { model_type: 'mistral', hidden_size: 5120, num_hidden_layers: 40, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 131072 },
    }, 'pixtral-12b')
    expect(pixtral.projector?.kind).toBe('pixtral_patch_merger')
    expect(pixtral.vision?.attention.attention_mode).toBe('block_diagonal')

    const internvl = parseConfig({
      architectures: ['InternVLChatModel'],
      model_type: 'internvl_chat',
      downsample_ratio: 0.5,
      vision_config: { model_type: 'intern_vit_6b', hidden_size: 3200, num_hidden_layers: 45, num_attention_heads: 25, image_size: 448, patch_size: 14, qk_normalization: true },
      llm_config: { model_type: 'qwen2', hidden_size: 4096, num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, intermediate_size: 14336, vocab_size: 151674 },
    }, 'internvl2.5-8b')
    expect(internvl.modality).toBe('vlm')
    expect(internvl.projector?.kind).toBe('pixel_unshuffle_mlp')
    expect(internvl.projector?.in_dim).toBe(3200 * 4)
    expect(internvl.vision?.attention.qk_norm).toBe(true)
    const internNodes = flattenTree(buildSemanticTree(internvl, [], 0, 0))
    expect(internNodes.some(n => n.id.includes('projector'))).toBe(true)
  })

  it('verifies spec against SafeTensors and catches shape mismatches', () => {
    const vit = parseConfig({
      architectures: ['ViTModel'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      image_size: 224,
      patch_size: 16,
    }, 'vit-check')

    const badTensors: TensorInfo[] = [
      {
        name: 'embeddings.patch_embeddings.projection.weight',
        shape: [768, 3, 14, 14], // mismatch: config says patch_size=16
        dtype: 'F32',
        numel: 768 * 3 * 14 * 14,
        bytes: 768 * 3 * 14 * 14 * 4,
        shard: 'model.safetensors',
        layer: null,
        module: 'vision_patch_embed',
        category: 'vision_embed',
        expert: null,
        is_verified_shape: true,
        component: 'vision',
      },
    ]
    const res = verifySpecAgainstTensors(vit, badTensors)
    expect(res.status).toBe('mismatch')
    expect(res.issues[0].code).toBe('patch_embed_shape')
  })

  it('uses both rectangular patch axes for ViT tokens and projection parameters', () => {
    const square = parseConfig(vitConfig, 'square')
    const rect = parseConfig({ ...vitConfig, patch_size: [16, 8] }, 'rect')
    expect(square.vision?.num_patches).toBe(196)
    expect(rect.vision?.num_patches).toBe(392)
    expect(rect.vision?.num_vision_tokens).toBe(393)
    expect(buildVisionPatches(rect)).toMatchObject({ rows: 14, cols: 28, numPatches: 392 })
    const stem = flattenTree(buildSemanticTree(rect, [], 0, 0)).find(n => n.kind === 'patch_embed')
    expect(stem?.shape_str).toBe('[768 × 3 × 16 × 8]')
    expect(stem?.sublabel).toContain('16×8')
    const delta = (196 - 3 * 16 * 8) * 768 // extra positions minus removed kernel weights
    expect(rect.embed_params - square.embed_params).toBe(delta)
    expect(rect.total_params - square.total_params).toBe(delta)
    const wide = parseConfig({ ...vitConfig, image_size: [225, 240], patch_size: [16, 8] }, 'wide')
    expect(wide.vision?.num_patches).toBe(14 * 30)
  })

  it.each([
    { name: 'rectangular Conv2d', patch: [16, 8], shape: [768, 3, 16, 8], temporal: null, channels: 3, status: 'verified' },
    { name: 'transposed Conv2d', patch: [16, 8], shape: [768, 3, 8, 16], temporal: null, channels: 3, status: 'mismatch', diagnosticChannels: '3' },
    { name: 'rectangular Conv3d', patch: [16, 8], shape: [768, 3, 2, 16, 8], temporal: 2, channels: 3, status: 'verified' },
    { name: 'rectangular linear', patch: [16, 8], shape: [768, 3 * 16 * 8], temporal: null, channels: 3, status: 'verified' },
    { name: 'Conv2d with one channel', shape: [768, 1, 16, 16], temporal: null, channels: 3, status: 'mismatch', diagnosticChannels: '3' },
    { name: 'Conv2d with three channels', shape: [768, 3, 16, 16], temporal: null, channels: 3, status: 'verified' },
    { name: 'Conv3d with one channel', shape: [768, 1, 2, 16, 16], temporal: 2, channels: 3, status: 'mismatch', diagnosticChannels: '3' },
    { name: 'Conv3d with three channels', shape: [768, 3, 2, 16, 16], temporal: 2, channels: 3, status: 'verified' },
    { name: 'Conv2d without configured channels', shape: [768, 1, 16, 16], temporal: null, channels: null, status: 'verified' },
    { name: 'flattened linear projection', shape: [768, 3 * 16 * 16], temporal: null, channels: 3, status: 'verified' },
    { name: 'flattened width mismatch without configured channels', shape: [768, 16 * 16], temporal: null, channels: null, status: 'mismatch', diagnosticChannels: '3' },
    { name: 'Conv2d spatial mismatch without configured channels', shape: [768, 1, 14, 14], temporal: null, channels: null, status: 'mismatch', diagnosticChannels: 'unknown' },
  ])('checks the patch projection shape for $name', ({ shape, temporal, channels, status, diagnosticChannels, patch }) => {
    const vision = parseConfig({
      architectures: ['ViTModel'],
      model_type: 'vit',
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      image_size: 224,
      patch_size: patch ?? 16,
      ...(temporal === null ? {} : { temporal_patch_size: temporal }),
      ...(channels === null ? {} : { num_channels: channels }),
    }, 'vision-patch-check')
    const numel = shape.reduce((n, dim) => n * dim, 1)
    const result = verifySpecAgainstTensors(vision, [{
      name: 'embeddings.patch_embeddings.projection.weight',
      shape,
      dtype: 'F16',
      numel,
      bytes: numel * 2,
      shard: 'model.safetensors',
      layer: null,
      module: 'vision_patch_embed',
      category: 'vision_embed',
      expert: null,
      is_verified_shape: true,
      component: 'vision',
    }])

    expect(result.status).toBe(status)
    if (status === 'mismatch') {
      expect(result.issues).toHaveLength(1)
      expect(result.issues[0]).toMatchObject({ code: 'patch_embed_shape', severity: 'mismatch' })
      expect(result.issues[0].message).toContain(`C=${diagnosticChannels},`)
    } else {
      expect(result.issues).toEqual([])
      if (shape.length === 2) expect(vision.vision?.patch_embed_kind).toBe('linear')
    }
  })

  it('aborts HTTP 200 SafeTensors streams without downloading multi-GB weights & avoids 404 when index.json exists', async () => {
    const cancelSpy = vi.fn(async () => {})
    const arrayBufferSpy = vi.fn(async () => new ArrayBuffer(0))

    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      status: 200,
      headers: new Headers({ 'Content-Length': '5000000000' }), // 5 GB ignoring Range!
      body: { cancel: cancelSpy },
      arrayBuffer: arrayBufferSpy,
    })) as any

    const header = await fetchShardHeader('https://huggingface.co/fake/model/resolve/main/model.safetensors', 'abort-200')
    expect(header).toBeNull()
    expect(cancelSpy).toHaveBeenCalledTimes(1)
    expect(arrayBufferSpy).not.toHaveBeenCalled()

    // Sharded model index.json should be checked before single model.safetensors (0 probes to model.safetensors)
    clearTensorCache()
    const requestedUrls: string[] = []
    const smallHeaderPayload = JSON.stringify({
      'model.embed_tokens.weight': { dtype: 'BF16', shape: [100, 64], data_offsets: [0, 12800] },
    })
    const headerBytes = new TextEncoder().encode(smallHeaderPayload)
    const safetensorsProbe = new Uint8Array(8 + headerBytes.length)
    new DataView(safetensorsProbe.buffer).setUint32(0, headerBytes.length, true)
    safetensorsProbe.set(headerBytes, 8)

    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      requestedUrls.push(s)
      if (s.endsWith('model.safetensors.index.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            weight_map: { 'model.embed_tokens.weight': 'model-00001-of-00002.safetensors' },
          }),
        } as any
      }
      return {
        ok: true,
        status: 206,
        headers: new Headers({ 'Content-Range': `bytes 0-${safetensorsProbe.length - 1}/999999` }),
        arrayBuffer: async () => safetensorsProbe.buffer,
      } as any
    }) as any

    const inv = await fetchInventory('org/sharded-model')
    expect(inv.available).toBe(true)
    expect(requestedUrls.some(u => u.endsWith('/model.safetensors'))).toBe(false)
    expect(indexTensors(inv.tensors).find(null, 'unknown').length).toBe(1)

    // When HF tree API lists single model.safetensors, index.json is NOT probed (zero 404s)
    clearTensorCache()
    const singleUrls: string[] = []
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      singleUrls.push(s)
      if (s.includes('/api/models/') && s.includes('/tree/')) {
        return {
          ok: true,
          status: 200,
          json: async () => [{ path: 'config.json' }, { path: 'model.safetensors' }],
        } as any
      }
      return {
        ok: true,
        status: 206,
        headers: new Headers({ 'Content-Range': `bytes 0-${safetensorsProbe.length - 1}/999999` }),
        arrayBuffer: async () => safetensorsProbe.buffer,
      } as any
    }) as any

    const singleInv = await fetchInventory('org/single-model')
    expect(singleInv.available).toBe(true)
    expect(singleUrls.some(u => u.endsWith('model.safetensors.index.json'))).toBe(false)
    expect(singleUrls.some(u => u.endsWith('/model.safetensors'))).toBe(true)
  })

  it('evicts aborted/rejected promises from api.ts cache and classifies HTTP errors', async () => {
    let calls = 0
    globalThis.fetch = vi.fn(async () => {
      calls++
      if (calls === 1) {
        return { ok: false, status: 403 } as any
      }
      return {
        ok: true,
        status: 200,
        json: async () => qwenFixture,
      } as any
    }) as any

    await expect(fetchArchSpec('gated/model')).rejects.toThrow(HuggingFaceApiError)
    // Second call must NOT receive poisoned cached rejection
    const spec = await fetchArchSpec('gated/model')
    expect(spec.hidden_size).toBe(1024)
    expect(calls).toBeGreaterThanOrEqual(2)

    // Inventory abort eviction
    const ac = new AbortController()
    ac.abort()
    await expect(fetchModelInventory('gated/model', ac.signal)).rejects.toThrow()
  })

  it('survives StrictMode double-mount abort without failing second subscriber', async () => {
    globalThis.fetch = vi.fn(async (url: any) => {
      await new Promise(r => setTimeout(r, 10))
      if (String(url).includes('config.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => qwenFixture,
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const c1 = new AbortController()
    const c2 = new AbortController()

    const p1 = fetchArchSpec('strictmode/qwen', c1.signal)
    const inv1 = fetchModelInventory('strictmode/qwen', c1.signal)

    // StrictMode synchronously aborts mount 1 and mounts mount 2 before microtasks settle
    c1.abort()
    const p2 = fetchArchSpec('strictmode/qwen', c2.signal)
    const inv2 = fetchModelInventory('strictmode/qwen', c2.signal)

    await expect(p1).rejects.toMatchObject({ name: 'AbortError' })
    await expect(inv1).rejects.toMatchObject({ name: 'AbortError' })

    const spec = await p2
    const inv = await inv2
    expect(spec.hidden_size).toBe(1024)
    expect(inv.available).toBe(false)
  })

  it('resolves Hugging Face diff_dict LLaVA-1.5 text_config via _name_or_path and LlamaConfig defaults', async () => {
    const llavaDiffCfg = {
      architectures: ['LlavaForConditionalGeneration'],
      model_type: 'llava',
      projector_hidden_act: 'gelu',
      tie_word_embeddings: false,
      vocab_size: 32064,
      vision_feature_layer: -2,
      vision_feature_select_strategy: 'default',
      text_config: {
        _name_or_path: 'lmsys/vicuna-7b-v1.5',
        architectures: ['LlamaForCausalLM'],
        max_position_embeddings: 4096,
        model_type: 'llama',
        rms_norm_eps: 1e-5,
        torch_dtype: 'float16',
        vocab_size: 32064,
      },
      vision_config: {
        hidden_size: 1024,
        image_size: 336,
        intermediate_size: 4096,
        model_type: 'clip_vision_model',
        num_attention_heads: 16,
        num_hidden_layers: 24,
        patch_size: 14,
      },
    }

    // 1. Offline parseConfig fallback succeeds without throwing
    const offlineSpec = parseConfig(llavaDiffCfg, 'llava-hf/llava-1.5-7b-hf')
    expect(offlineSpec.modality).toBe('vlm')
    expect(offlineSpec.hidden_size).toBe(4096)
    expect(offlineSpec.num_layers).toBe(32)
    expect(offlineSpec.intermediate_size).toBe(11008)
    expect(offlineSpec.positional).toBe('rope')

    // 2. fetchArchSpec resolves _name_or_path base repo config when available
    clearApiCache()
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      if (s.includes('llava-hf/llava-1.5-7b-hf')) {
        return { ok: true, status: 200, json: async () => llavaDiffCfg } as any
      }
      if (s.includes('lmsys/vicuna-7b-v1.5')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            hidden_size: 4096,
            num_hidden_layers: 32,
            num_attention_heads: 32,
            num_key_value_heads: 32,
            intermediate_size: 11008,
            hidden_act: 'silu',
            vocab_size: 32000,
          }),
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const onlineSpec = await fetchArchSpec('llava-hf/llava-1.5-7b-hf')
    expect(onlineSpec.modality).toBe('vlm')
    expect(onlineSpec.vocab_size).toBe(32064) // preserved from outer/text_config over 32000
    expect(onlineSpec.hidden_size).toBe(4096)
    expect(onlineSpec.num_layers).toBe(32)
    expect(onlineSpec.projector?.kind).toBe('mlp2x_gelu')
  })

  it('applies SigLIP/SigLIP2 to_diff_dict() defaults and NaFlex num_patches fallback', () => {
    const siglip2Diff = parseConfig({
      architectures: ['Siglip2Model'],
      model_type: 'siglip2',
      vision_config: {
        model_type: 'siglip2_vision_model',
      },
    }, 'google/siglip2-base-patch16-224')
    expect(siglip2Diff.modality).toBe('vision')
    expect(siglip2Diff.vision?.hidden_size).toBe(768)
    expect(siglip2Diff.vision?.num_layers).toBe(12)
    expect(siglip2Diff.vision?.attention.num_heads).toBe(12)
    expect(siglip2Diff.vision?.intermediate_size).toBe(3072)
    expect(siglip2Diff.vision?.patch_size).toBe(16)
    expect(siglip2Diff.vision?.image_size).toBe(224)
    expect(siglip2Diff.vision?.num_patches).toBe(196)
    expect(siglip2Diff.metadata_note).toContain('SiglipVisionConfig defaults')

    const siglip2Naflex = parseConfig({
      architectures: ['Siglip2VisionModel'],
      model_type: 'siglip2_vision_model',
      num_patches: 256,
    }, 'google/siglip2-base-patch16-naflex')
    expect(siglip2Naflex.vision?.hidden_size).toBe(768)
    expect(siglip2Naflex.vision?.image_size).toBeNull()
    expect(siglip2Naflex.vision?.num_patches).toBe(256)
    expect(siglip2Naflex.vision?.num_vision_tokens).toBe(256)

    const siglipExplicit = parseConfig({
      architectures: ['SiglipVisionModel'],
      model_type: 'siglip_vision_model',
      hidden_size: 1152,
      num_hidden_layers: 27,
      num_attention_heads: 16,
      intermediate_size: 4304,
      patch_size: 14,
      image_size: 384,
    }, 'google/siglip-so400m-patch14-384')
    expect(siglipExplicit.vision?.hidden_size).toBe(1152)
    expect(siglipExplicit.vision?.num_patches).toBe(27 * 27)
    expect(siglipExplicit.metadata_note).toBeNull()
  })

  it('verifies Mistral3 pixtral_patch_merger with norm, merging_layer, linear_1, and linear_2 without false mismatch', () => {
    const mistral3 = parseConfig({
      architectures: ['Mistral3ForConditionalGeneration'],
      model_type: 'mistral3',
      spatial_merge_size: 2,
      vision_config: {
        model_type: 'pixtral',
        hidden_size: 1024,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        image_size: 1540,
        patch_size: 14,
      },
      text_config: {
        model_type: 'mistral',
        hidden_size: 5120,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        intermediate_size: 14336,
        vocab_size: 131072,
      },
    }, 'mistralai/Mistral-Small-3.1-24B-Instruct-2503')

    const mkTensor = (name: string, shape: number[]): TensorInfo => {
      const numel = shape.reduce((a, b) => a * b, 1)
      return {
        name,
        shape,
        dtype: 'BF16',
        numel,
        bytes: numel * 2,
        shard: 'model-00001-of-00010.safetensors',
        layer: null,
        module: 'unknown',
        category: 'unknown',
        expert: null,
        is_verified_shape: true,
      }
    }

    const validTensors = annotate([
      mkTensor('multi_modal_projector.norm.weight', [1024]),
      mkTensor('multi_modal_projector.patch_merger.merging_layer.weight', [1024, 4096]),
      mkTensor('multi_modal_projector.linear_1.weight', [5120, 1024]),
      mkTensor('multi_modal_projector.linear_2.weight', [5120, 5120]),
    ])
    const okRes = verifySpecAgainstTensors(mistral3, validTensors)
    expect(okRes.status).toBe('verified')
    expect(okRes.issues).toHaveLength(0)

    const badL1 = annotate([
      mkTensor('multi_modal_projector.patch_merger.merging_layer.weight', [1024, 4096]),
      mkTensor('multi_modal_projector.linear_1.weight', [4096, 1024]),
    ])
    const badRes = verifySpecAgainstTensors(mistral3, badL1)
    expect(badRes.status).toBe('mismatch')
    expect(badRes.issues[0].code).toBe('projector_out_dim')
  })

  it('parses Qwen4-MoE vision and verifies its spatial merger tensor shapes', () => {
    const qwen4 = parseConfig(qwen4Config, 'Qwen/Qwen4-35B-A3B')

    expect(qwen4.modality).toBe('vlm')
    expect(qwen4.projector?.kind).toBe('qwen_spatial_merger')
    expect(qwen4.projector?.in_dim).toBe(4608)
    expect(qwen4.projector?.out_dim).toBe(2048)

    const mkTensor = (name: string, shape: number[]): TensorInfo => ({
      name,
      shape,
      dtype: 'BF16',
      numel: shape.reduce((a, b) => a * b, 1),
      bytes: 0,
      shard: 'model-00001.safetensors',
      layer: null,
      module: 'unknown',
      category: 'unknown',
      expert: null,
      is_verified_shape: true,
    })

    const result = verifySpecAgainstTensors(qwen4, annotate([
      mkTensor('model.visual.merger.mlp.0.weight', [4608, 1152]),
      mkTensor('model.visual.merger.mlp.2.weight', [2048, 4608]),
    ]))
    expect(result.status).toBe('verified')
    expect(result.issues).toHaveLength(0)
  })

  it('parses Qwen3-VL-MoE and Gemma 3 sliding_window_pattern layer_types accurately', () => {
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_moe')).toBe(true)
    expect(QK_NORM_MODEL_TYPES.has('qwen3_vl_moe_text')).toBe(true)

    const qwen3VlMoe = parseConfig({
      architectures: ['Qwen3VLMoeForConditionalGeneration'],
      model_type: 'qwen3_vl_moe',
      vision_config: {
        model_type: 'qwen3_vl_moe',
        depth: 27,
        hidden_size: 1152,
        intermediate_size: 4304,
        num_heads: 16,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 2048,
      },
      text_config: {
        model_type: 'qwen3_vl_moe_text',
        hidden_size: 2048,
        num_hidden_layers: 48,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        moe_intermediate_size: 768,
        num_experts: 128,
        num_experts_per_tok: 8,
        vocab_size: 151936,
        rope_theta: 5000000,
      },
    }, 'Qwen/Qwen3-VL-30B-A3B-Instruct')

    expect(qwen3VlMoe.modality).toBe('vlm')
    expect(qwen3VlMoe.attention.qk_norm).toBe(true)
    expect(qwen3VlMoe.is_moe).toBe(true)
    expect(qwen3VlMoe.vision?.patch_embed_kind).toBe('conv3d')
    expect(qwen3VlMoe.vision?.positional).toBe('rope_2d')
    expect(qwen3VlMoe.vision?.attention.qkv_fused).toBe(true)
    expect(qwen3VlMoe.vision?.norm_type).toBe('rmsnorm')
    expect(qwen3VlMoe.projector?.kind).toBe('qwen_spatial_merger')

    const gemma3 = parseConfig({
      architectures: ['Gemma3ForConditionalGeneration'],
      model_type: 'gemma3',
      mm_tokens_per_image: 256,
      vision_config: {
        model_type: 'siglip_vision_model',
        hidden_size: 1152,
        num_hidden_layers: 27,
        num_attention_heads: 16,
        intermediate_size: 4304,
        image_size: 896,
        patch_size: 14,
      },
      text_config: {
        model_type: 'gemma3_text',
        hidden_size: 2560,
        num_hidden_layers: 34,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 256,
        intermediate_size: 10240,
        vocab_size: 262208,
        sliding_window: 1024,
        sliding_window_pattern: 6,
      },
    }, 'google/gemma-3-4b-it')

    expect(gemma3.layer_types).toHaveLength(34)
    expect(gemma3.layer_types?.[0]).toBe('sliding_attention')
    expect(gemma3.layer_types?.[5]).toBe('full_attention')
    expect(gemma3.layer_types?.[11]).toBe('full_attention')
    expect(gemma3.layer_types?.[29]).toBe('full_attention')
  })

  it('threads selectedVisionLayer and activeStage through generateDiagramSvg', async () => {
    clearApiCache()
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      if (s.includes('config.json')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            architectures: ['Qwen2_5_VLForConditionalGeneration'],
            model_type: 'qwen2_5_vl',
            hidden_size: 3584,
            num_hidden_layers: 28,
            num_attention_heads: 28,
            num_key_value_heads: 4,
            intermediate_size: 18944,
            vocab_size: 152064,
            vision_config: {
              model_type: 'qwen2_5_vl',
              hidden_size: 1280,
              depth: 32,
              num_heads: 16,
              intermediate_size: 3420,
              patch_size: 14,
              window_size: 112,
              fullatt_block_indexes: [7, 15, 23, 31],
            },
          }),
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any

    const svgVisionL7 = await generateDiagramSvg('org/qwen-vl-svg', 'preset2', {
      selectedLayer: 0,
      selectedVisionLayer: 7,
      activeStage: 'vision',
    })
    expect(svgVisionL7).toContain('<svg')
    expect(svgVisionL7).toContain('Full Self-Attention')
    expect(svgVisionL7).not.toContain('Windowed')
    expect(svgVisionL7).toContain('Vision MLP FC1')
    expect(svgVisionL7).not.toContain('Gate Projection')
  })

  it('Batch A: parses BLOOM (n_embed, ALiBi, fused QKV, biases), SwinV2 list heads, and rejects custom TTS configs', () => {
    const bloom = parseConfig({
      architectures: ['BloomForCausalLM'],
      model_type: 'bloom',
      n_embed: 14336,
      n_layer: 70,
      num_attention_heads: 112,
      layer_norm_epsilon: 1e-5,
      vocab_size: 250880,
    }, 'bigscience/bloom')
    expect(bloom.modality).toBe('llm')
    expect(bloom.hidden_size).toBe(14336)
    expect(bloom.num_layers).toBe(70)
    expect(bloom.attention.num_heads).toBe(112)
    expect(bloom.attention.kind).toBe('MHA')
    expect(bloom.attention.qkv_fused).toBe(true)
    expect(bloom.attention.attention_bias).toBe(true)
    expect(bloom.positional).toBe('alibi')
    expect(bloom.norm_type).toBe('layernorm')
    expect(bloom.mlp_bias).toBe(true)

    const swinv2 = parseConfig({
      architectures: ['Swinv2ForImageClassification'],
      model_type: 'swinv2',
      hidden_size: 768,
      num_layers: 4,
      num_heads: [3, 6, 12, 24],
      image_size: 256,
      patch_size: 4,
      window_size: 16,
      mlp_ratio: 4.0,
    }, 'microsoft/swinv2-tiny-patch4-window16-256')
    expect(swinv2.modality).toBe('vision')
    expect(swinv2.vision?.attention.num_heads).toBe(24)
    expect(swinv2.vision?.attention.head_dim).toBe(32)
    expect(Number.isFinite(swinv2.total_params)).toBe(true)

    const kokoro = parseConfig(
      { istftnet: {}, plbert: {}, n_mels: 80, hidden_dim: 512, n_layer: 3 },
      'hexgrad/Kokoro-82M'
    )
    expect(kokoro.domainClassification?.domainFamily).toBe('audio')
    expect(kokoro.domainClassification?.subfamilyId).toBe('audio.neural_vocoder')
    expect(kokoro.subfamilyGraph?.nodes.length).toBeGreaterThanOrEqual(3)

    const omnivoice = parseConfig(
      { architectures: ['OmniVoice'], model_type: 'omnivoice', llm_config: { hidden_size: 1024, num_hidden_layers: 28 } },
      'k2-fsa/OmniVoice'
    )
    expect(omnivoice.domainClassification?.domainFamily).toBe('audio')
    expect(omnivoice.domainClassification?.subfamilyId).toBe('audio.ar_codec_tts_music')
    expect(omnivoice.subfamilyGraph?.nodes.length).toBeGreaterThanOrEqual(3)

    // Verify 2D linear patch_embedding + 256 pos_embed from SafeTensors (SigLIP2-NaFlex) without false mismatch
    const naflexSpec = parseConfig({
      architectures: ['Siglip2Model'],
      model_type: 'siglip2',
      vision_config: { model_type: 'siglip2_vision_model' },
    }, 'google/siglip2-base-patch16-naflex')
    const naflexCheck = verifySpecAgainstTensors(naflexSpec, [
      { name: 'vision_model.embeddings.patch_embedding.weight', shape: [768, 768], dtype: 'F32', numel: 768 * 768, bytes: 768 * 768 * 4, shard: 'model.safetensors', component: 'vision', layer: null, module: 'vision_patch_embed', category: 'vision_embed', expert: null, is_verified_shape: true },
      { name: 'vision_model.embeddings.position_embedding.weight', shape: [256, 768], dtype: 'F32', numel: 256 * 768, bytes: 256 * 768 * 4, shard: 'model.safetensors', component: 'vision', layer: null, module: 'vision_pos_embed', category: 'vision_embed', expert: null, is_verified_shape: true },
    ])
    expect(naflexCheck.status).toBe('verified')
    expect(naflexCheck.issues).toHaveLength(0)
    expect(naflexSpec.vision?.patch_embed_kind).toBe('linear')
    expect(naflexSpec.vision?.num_patches).toBe(256)
    expect(naflexSpec.vision?.image_size).toBeNull()
  })

  it('Batch B: classifies encoder_only models cleanly across BERT, RoBERTa MLM, XLM-R Classifier, ModernBERT, GTE, NomicBERT, DistilBERT, DeBERTa', () => {
    const minilm = parseConfig({
      model_type: 'bert',
      architectures: ['BertModel'],
      hidden_size: 384,
      num_hidden_layers: 6,
      num_attention_heads: 12,
      intermediate_size: 1536,
      max_position_embeddings: 512,
      vocab_size: 30522,
    }, 'sentence-transformers/all-MiniLM-L6-v2')
    expect(minilm.modality).toBe('encoder_only')
    expect(minilm.encoder_head_type).toBe('pooler')
    expect(minilm.norm_mode).toBe('post')
    expect(minilm.positional).toBe('learned')
    expect(minilm.kv_cache_per_token_bytes).toBe(0)
    expect(minilm.tied_embeddings).toBe(false)

    const roberta = parseConfig({
      model_type: 'roberta',
      architectures: ['RobertaForMaskedLM'],
      hidden_size: 768,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 3072,
      max_position_embeddings: 514,
      vocab_size: 50265,
    }, 'FacebookAI/roberta-base')
    expect(roberta.modality).toBe('encoder_only')
    expect(roberta.encoder_head_type).toBe('masked_lm')
    expect(roberta.tied_embeddings).toBe(true)
    const robertaCheck = verifySpecAgainstTensors(roberta, [
      { name: 'lm_head.dense.weight', shape: [768, 768], dtype: 'F32', numel: 768 * 768, bytes: 768 * 768 * 4, shard: 'model.safetensors', component: 'head', layer: null, module: 'lm_head', category: 'lm_head', expert: null, is_verified_shape: true },
      { name: 'lm_head.bias', shape: [50265], dtype: 'F32', numel: 50265, bytes: 50265 * 4, shard: 'model.safetensors', component: 'head', layer: null, module: 'lm_head', category: 'lm_head', expert: null, is_verified_shape: true },
    ])
    expect(robertaCheck.status).toBe('verified')
    expect(roberta.tied_embeddings).toBe(true)

    const reranker = parseConfig({
      model_type: 'xlm-roberta',
      architectures: ['XLMRobertaForSequenceClassification'],
      hidden_size: 1024,
      num_hidden_layers: 24,
      num_attention_heads: 16,
      intermediate_size: 4096,
      max_position_embeddings: 8194,
      vocab_size: 250002,
      id2label: { '0': 'LABEL_0' },
    }, 'BAAI/bge-reranker-v2-m3')
    expect(reranker.modality).toBe('encoder_only')
    expect(reranker.encoder_head_type).toBe('classifier')
    expect(reranker.num_labels).toBe(1)

    const modernbert = parseConfig({
      model_type: 'modernbert',
      architectures: ['ModernBertModel'],
      hidden_size: 384,
      num_hidden_layers: 12,
      num_attention_heads: 12,
      intermediate_size: 1536,
      hidden_act: 'gelu',
      max_position_embeddings: 8192,
      local_attention: 128,
      global_attn_every_n_layers: 3,
      global_rope_theta: 80000,
      attention_bias: false,
      mlp_bias: false,
      vocab_size: 50368,
    }, 'ibm-granite/granite-embedding-small-english-r2')
    expect(modernbert.modality).toBe('encoder_only')
    expect(modernbert.norm_mode).toBe('pre')
    expect(modernbert.is_gated_mlp).toBe(true)
    expect(modernbert.activation).toBe('geglu')
    expect(modernbert.positional).toBe('rope')
    expect(modernbert.rope_theta).toBe(80000)
    expect(modernbert.attention.qkv_fused).toBe(true)
    expect(modernbert.attention.sliding_window).toBe(128)
    expect(modernbert.layer_types?.[0]).toBe('full_attention')
    expect(modernbert.layer_types?.[1]).toBe('sliding_attention')

    const distil = parseConfig({
      model_type: 'distilbert',
      architectures: ['DistilBertForMaskedLM'],
      dim: 768,
      n_layers: 6,
      n_heads: 12,
      hidden_dim: 2304,
      vocab_size: 30522,
      max_position_embeddings: 512,
    }, 'distilbert-custom')
    expect(distil.modality).toBe('encoder_only')
    expect(distil.intermediate_size).toBe(2304)
    expect(distil.kv_cache_per_token_bytes).toBe(0)
  })

  it('rejects zero, negative, and fractional attention head counts with the offending field name', () => {
    const base = { model_type: 'llama', hidden_size: 512, num_hidden_layers: 2, intermediate_size: 1024, vocab_size: 1000 }
    expect(() => parseConfig({ ...base, num_attention_heads: 0 }, 'zero-heads')).toThrow(
      /num_attention_heads must be a positive integer \(got 0\)/
    )
    expect(() => parseConfig({ ...base, num_attention_heads: -4 }, 'neg-heads')).toThrow(
      /num_attention_heads must be a positive integer \(got -4\)/
    )
    expect(() => parseConfig({ ...base, n_head: 2.5 }, 'frac-heads')).toThrow(
      /n_head must be a positive integer \(got 2\.5\)/
    )
    expect(() => parseConfig({ ...base, num_heads: 0 }, 'alt-num-heads')).toThrow(
      /num_heads must be a positive integer \(got 0\)/
    )
    expect(() => parseConfig({ ...base, n_heads: 0 }, 'alt-n-heads')).toThrow(
      /n_heads must be a positive integer \(got 0\)/
    )
    expect(() => parseConfig({ ...base, num_attention_heads: 8, head_dim: 64.5 }, 'frac-head-dim')).toThrow(
      /head_dim must be a positive integer \(got 64\.5\)/
    )
    const valid = parseConfig({ ...base, num_attention_heads: 8 }, 'valid-heads')
    expect(valid.attention.num_heads).toBe(8)
    expect(valid.attention.head_dim).toBe(64)
  })

  it('estimates BART attention with separate encoder and decoder head widths', () => {
    const config = {
      model_type: 'bart', architectures: ['BartForConditionalGeneration'], is_encoder_decoder: true,
      d_model: 512, encoder_layers: 3, decoder_layers: 6, decoder_attention_heads: 4,
      encoder_ffn_dim: 2048, decoder_ffn_dim: 2048, vocab_size: 5000,
    }
    const parse = (encoder_attention_heads: number, overrides = {}) =>
      parseConfig({ ...config, encoder_attention_heads, ...overrides }, 'bart-test')
    const estimate = (heads: number, overrides = {}) => parse(heads, overrides).total_params
    expect(parse(8, { num_attention_heads: 8 }).kv_cache_per_token_bytes).toBe(6 * 2 * 512 * 2)
    expect(() => parse(0)).toThrow(/head counts/)
    expect(() => parse(8, { decoder_attention_heads: 0 })).toThrow(/head counts/)
    expect(estimate(8)).toBe(estimate(4))
    expect(estimate(4)).toBe(estimate(4, { head_dim: 128 }))
    // Four extra heads per projection in each of the three encoder layers.
    const extra = 3 * 4 * 512 * 4 * 64
    for (const explicit of [{ d_kv: 64 }, { head_dim: 64 }]) {
      expect(estimate(8, explicit) - estimate(4, explicit)).toBe(extra)
    }
  })

  it('Batch C: renders encoder_decoder (T5, Chronos-Bolt, Florence-2) & Chronos-2 across tree, 2D SVG, 3D Atlas, and Flow', async () => {
    const { buildSemanticTree } = await import('./engine/semantic/tree')
    const { computeDiagramLayout } = await import('./engine/semantic/layout')
    const { renderSemanticDiagram } = await import('./engine/semantic/render')
    const { buildFlowTimeline } = await import('./engine/semantic/flowSimulation')
    const { buildModelAtlas } = await import('./visualization/diagram/atlas/buildAtlas')

    const t5 = parseConfig({
      model_type: 't5',
      architectures: ['T5ForConditionalGeneration'],
      is_encoder_decoder: true,
      d_model: 512,
      d_ff: 2048,
      d_kv: 64,
      num_heads: 8,
      num_layers: 6,
      vocab_size: 32128,
      relative_attention_num_buckets: 32,
    }, 'google-t5/t5-small')

    expect(t5.modality).toBe('encoder_decoder')
    expect(t5.encoder_decoder?.encoder_layers).toBe(6)
    expect(t5.encoder_decoder?.decoder_layers).toBe(6)
    expect(t5.kv_cache_per_token_bytes).toBe(6 * 2 * 8 * 64 * 2)

    const mapped = annotate([
      { name: 'encoder.block.0.layer.0.SelfAttention.q.weight', shape: [512, 512], dtype: 'F32', numel: 262144, bytes: 1048576, shard: 'm.safetensors', layer: null, module: 'unknown', category: 'unknown', expert: null, is_verified_shape: true },
      { name: 'decoder.block.0.layer.1.EncDecAttention.k.weight', shape: [512, 512], dtype: 'F32', numel: 262144, bytes: 1048576, shard: 'm.safetensors', layer: null, module: 'unknown', category: 'unknown', expert: null, is_verified_shape: true },
      { name: 'decoder.block.0.layer.2.DenseReluDense.wi.weight', shape: [2048, 512], dtype: 'F32', numel: 1048576, bytes: 4194304, shard: 'm.safetensors', layer: null, module: 'unknown', category: 'unknown', expert: null, is_verified_shape: true },
    ])
    expect(mapped[0].component).toBe('encoder')
    expect(mapped[1].component).toBe('decoder')
    expect(mapped[1].module).toBe('cross_attention')
    expect(mapped[2].module).toBe('mlp')

    const state = {
      preset: 2 as const,
      expandedIds: new Set<string>(),
      collapsedIds: new Set<string>(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    }
    const tree = buildSemanticTree(t5, mapped, 0, 0)
    const layout = computeDiagramLayout(tree, t5, state)
    const svg = renderSemanticDiagram(layout, t5, state)
    expect(svg).toContain('Encoder blocks')
    expect(svg).toContain('Decoder blocks')
    expect(svg).toContain('Cross-Attention')

    const timeline = buildFlowTimeline(t5, tree, layout, { preset: 2, selectedLayer: 0, selectedVisionLayer: 0, prompt: 'translate English to German:' })
    expect(timeline.some(s => s.id === 'enc_attention')).toBe(true)
    expect(timeline.some(s => s.id === 'cross_attention')).toBe(true)

    const { narrateStage } = await import('./visualization/diagram/scene3dNarration')
    const atlas = buildModelAtlas(t5, {
      preset: 2,
      selectedLayer: 0,
      selectedVisionLayer: 0,
      tokens: [{ text: 'hello', tokenId: 1 }],
      grid: null,
      depth: 'standard',
    })
    expect(atlas.sections.some(s => s.id === 'enc_output')).toBe(true)
    expect(atlas.sections.some(s => s.id === 'enc_opened')).toBe(true)
    expect(atlas.blockById.has('enc_memory')).toBe(true)
    const secIds = atlas.sections.map(s => s.id)
    expect(new Set(secIds).size).toBe(secIds.length)

    const crossStage = timeline.find(s => s.id === 'cross_attention')!
    const crossNarr = narrateStage(crossStage, { spec: t5, tokens: ['hello'], grid: null, layer: 0, visionLayer: 0 })
    expect(crossNarr.chapter).toBe('Cross-Attention')
    expect(crossNarr.headline).toContain('encoder memory')
    const encAfterStage = timeline.find(s => s.id === 'enc_layer_stack_after')
    expect(encAfterStage).toBeTruthy()
    const encAfterNarr = narrateStage(encAfterStage!, { spec: t5, tokens: ['hello'], grid: null, layer: 0, visionLayer: 0 })
    expect(encAfterNarr.chapter).toBe('Encoder layers 1-5')

    const florence = parseConfig({
      _name_or_path: 'florence2',
      model_type: 'florence2',
      architectures: ['Florence2ForConditionalGeneration'],
      is_encoder_decoder: true,
      projection_dim: 768,
      vision_config: {
        model_type: 'davit',
        dim_embed: [128, 256, 512, 1024],
        depths: [1, 1, 9, 1],
        num_heads: [4, 8, 16, 32],
        num_groups: [4, 8, 16, 32],
        patch_size: [7, 3, 3, 3],
        patch_stride: [4, 2, 2, 2],
        patch_padding: [3, 1, 1, 1],
        window_size: 12,
        projection_dim: 768,
      },
      text_config: {
        is_encoder_decoder: true,
        d_model: 768,
        encoder_layers: 6,
        decoder_layers: 6,
        encoder_attention_heads: 12,
        decoder_attention_heads: 12,
        encoder_ffn_dim: 3072,
        decoder_ffn_dim: 3072,
        vocab_size: 51289,
        max_position_embeddings: 1024,
        normalize_before: false,
        num_hidden_layers: 6,
      },
    }, 'microsoft/Florence-2-base')
    expect(florence.modality).toBe('encoder_decoder')
    expect(florence.vision?.num_layers).toBe(12)
    expect(florence.projector?.in_dim).toBe(1024)
    expect(florence.projector?.out_dim).toBe(768)
    const flTree = buildSemanticTree(florence, [], 0, 0)
    const flLayout = computeDiagramLayout(flTree, florence, state)
    const flSvg = renderSemanticDiagram(flLayout, florence, state)
    expect(flSvg).toContain('Vision Blocks')
    expect(flSvg).toContain('Encoder blocks')
    expect(flSvg).toContain('Decoder blocks')
    const flAtlas = buildModelAtlas(florence, {
      preset: 2,
      selectedLayer: 0,
      selectedVisionLayer: 0,
      tokens: [{ text: 'hello', tokenId: 1 }],
      grid: null,
      depth: 'standard',
    })
    const flSecIds = flAtlas.sections.map(s => s.id)
    expect(new Set(flSecIds).size).toBe(flSecIds.length)

    const { getWalkthroughSteps } = await import('./engine/semantic/walkthroughSteps')
    const { buildStructuralArchSpec } = await import('./engine/structural/structuralGraph')

    const chronos2 = parseConfig({
      model_type: 't5',
      architectures: ['Chronos2Model'],
      chronos_config: { context_length: 8192, input_patch_size: 16 },
      d_model: 768,
      d_ff: 3072,
      d_kv: 64,
      layer_norm_epsilon: 1e-6,
      num_heads: 12,
      num_layers: 12,
      vocab_size: 2,
      rope_theta: 10000.0,
    }, 'autogluon/chronos-2')
    expect(chronos2.norm_type).toBe('rmsnorm')
    expect(chronos2.context_length).toBe(8192)
    const c2Tree = buildSemanticTree(chronos2, [], 0, 0)
    const c2Layout = computeDiagramLayout(c2Tree, chronos2, state)
    const c2Svg = renderSemanticDiagram(c2Layout, chronos2, state)
    expect(c2Svg).not.toContain('0k')
    expect(c2Svg).not.toContain('Vocabulary size of')

    const t5WithLnEps = parseConfig({
      model_type: 't5',
      architectures: ['T5ForConditionalGeneration'],
      is_encoder_decoder: true,
      d_model: 512,
      d_ff: 2048,
      d_kv: 64,
      layer_norm_epsilon: 1e-6,
      num_heads: 8,
      num_layers: 6,
      vocab_size: 32128,
    }, 'google-t5/t5-small')
    expect(t5WithLnEps.norm_type).toBe('rmsnorm')
    expect(t5WithLnEps.total_params).toBe(60_506_112)

    const seq2seqWalk = getWalkthroughSteps(t5, tree)
    expect(seq2seqWalk.some(s => s.id === 'tour_seq2seq_encoder')).toBe(true)
    expect(seq2seqWalk.some(s => s.id === 'tour_seq2seq_cross_attn')).toBe(true)

    const structSpec = buildStructuralArchSpec('stabilityai/sdxl-test', [
      { name: 'unet.conv_in.weight', shape: [320, 4, 3, 3], dtype: 'F16', numel: 11520, bytes: 23040, shard: 'unet/diffusion_pytorch_model.safetensors', layer: null, module: 'unknown', category: 'unknown', expert: null, is_verified_shape: true },
    ])
    const structWalk = getWalkthroughSteps(structSpec)
    expect(structWalk[0]?.id).toBe('tour_structural_overview')
    expect(structWalk.some(s => s.id === 'tour_vision_head')).toBe(false)
  })

  it('parses Phi-3.5-Vision img_processor config (#20) and caches inventory distinctly per activeLayer (#15)', async () => {
    const phi3v = parseConfig({
      model_type: 'phi3_v',
      architectures: ['Phi3VForCausalLM'],
      hidden_size: 3072,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      intermediate_size: 8192,
      vocab_size: 32064,
      img_processor: {
        model_type: 'clip_vision_model',
        hidden_size: 1024,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        image_size: 336,
        patch_size: 14,
      },
    }, 'microsoft/Phi-3.5-vision-instruct')
    expect(phi3v.modality).toBe('vlm')
    expect(phi3v.vision?.hidden_size).toBe(1024)
    expect(phi3v.vision?.num_layers).toBe(24)
    expect(phi3v.vision?.patch_size).toBe(14)

    clearApiCache()
    const treeFetches: string[] = []
    const origFetch = globalThis.fetch
    globalThis.fetch = (async (url: any) => {
      const s = String(url)
      treeFetches.push(s)
      if (s.includes('/api/models/') && s.includes('/tree/')) {
        return { ok: true, status: 200, json: async () => [] }
      }
      return { ok: false, status: 404, json: async () => ({}) }
    }) as any

    try {
      await fetchModelInventory('org/demo-layer-cache', undefined, 0)
      await fetchModelInventory('org/demo-layer-cache', undefined, 1)
      // Base inventory reported unavailable; layer switches reuse the base result without extra tree fetches.
      expect(treeFetches.filter(u => u.includes('/tree/')).length).toBe(1)
    } finally {
      globalThis.fetch = origFetch
      clearApiCache()
    }
  })
})
