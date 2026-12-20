import type { ArchFamilyPlugin, TextFamilyOverrides, VisionFamilyOverrides } from './types'
import type { EncoderDecoderSpec, ProjectorSpec } from '../spec'

function sumNumericArray(val: unknown): number | null {
  if (!Array.isArray(val)) return null
  const nums = val.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
  return nums.length > 0 ? nums.reduce((a, b) => a + b, 0) : null
}

function lastNumeric(val: unknown): number | null {
  if (!Array.isArray(val)) return typeof val === 'number' ? val : null
  const nums = val.filter((x): x is number => typeof x === 'number' && Number.isFinite(x))
  return nums.length > 0 ? nums[nums.length - 1] : null
}

function parseChronosConfig(cfg: Record<string, any>): EncoderDecoderSpec['chronos'] {
  const cc = cfg.chronos_config
  if (!cc || typeof cc !== 'object') return null
  return {
    context_length: typeof cc.context_length === 'number' ? cc.context_length : undefined,
    input_patch_size: typeof cc.input_patch_size === 'number' ? cc.input_patch_size : undefined,
    prediction_length:
      typeof cc.prediction_length === 'number'
        ? cc.prediction_length
        : typeof cc.max_output_patches === 'number' && typeof cc.output_patch_size === 'number'
          ? cc.max_output_patches * cc.output_patch_size
          : undefined,
    num_quantiles: Array.isArray(cc.quantiles) ? cc.quantiles.length : undefined,
  }
}

const BART_SEQ2SEQ_TYPES = new Set([
  'bart',
  'mbart',
  'marian',
  'pegasus',
  'pegasus_x',
  'bigbird_pegasus',
  'led',
  'prophetnet',
  'plbart',
  'mvp',
  'blenderbot',
  'blenderbot-small',
  'm2m_100',
  'fsmt',
])

export const t5AndSeq2SeqFamily: ArchFamilyPlugin = {
  id: 't5_and_seq2seq',
  modelTypes: ['t5', 'mt5', 'umt5', 'longt5', 'bart', 'mbart', 'florence2', 'davit', ...BART_SEQ2SEQ_TYPES],
  architectures: [
    'T5ForConditionalGeneration',
    'T5Model',
    'T5EncoderModel',
    'MT5ForConditionalGeneration',
    'Chronos2Model',
    'ChronosBoltModelForForecasting',
    'BartForConditionalGeneration',
    'BartModel',
    'MBartForConditionalGeneration',
    'MarianMTModel',
    'PegasusForConditionalGeneration',
    'Florence2ForConditionalGeneration',
  ],
  matchesText(mt, outerMt, outerArch, cfg) {
    return (
      mt === 't5' ||
      mt === 'mt5' ||
      mt === 'umt5' ||
      mt === 'longt5' ||
      BART_SEQ2SEQ_TYPES.has(mt) ||
      mt === 'florence2' ||
      outerMt === 'florence2' ||
      outerArch.includes('T5') ||
      outerArch.includes('Chronos') ||
      outerArch.includes('Bart') ||
      outerArch.includes('Marian') ||
      outerArch.includes('Pegasus') ||
      outerArch.includes('Florence2') ||
      Boolean(cfg.chronos_config)
    )
  },
  applyTextOverrides({ mt, outerMt, outerArch, modality, cfg }) {
    const ov: TextFamilyOverrides = {}
    const isT5Like = mt === 't5' || mt === 'mt5' || mt === 'umt5' || mt === 'longt5' || outerArch.includes('T5') || outerArch.includes('Chronos')
    const isFlorenceOrBart = mt === 'florence2' || outerMt === 'florence2' || BART_SEQ2SEQ_TYPES.has(mt) || outerArch.includes('Bart') || outerArch.includes('Marian') || outerArch.includes('Pegasus') || outerArch.includes('Florence2')

    if (isT5Like) {
      const ffnProj = String(cfg.feed_forward_proj ?? cfg.dense_act_fn ?? 'relu').toLowerCase()
      const gated = Boolean(cfg.is_gated_act) || ffnProj.startsWith('gated-')
      const rawAct = ffnProj.replace(/^gated-/, '')
      ov.activation = rawAct === 'gelu_new' || rawAct === 'gelu' ? 'gelu' : rawAct || 'relu'
      ov.isGatedMlp = gated
      ov.headDimKeys = ['d_kv']
      ov.intermediateKeys = ['d_ff']
      ov.normTypeDefault = 'rmsnorm'
      ov.normTypeOverride = 'rmsnorm'
      ov.normMode = 'pre'
      ov.attentionBiasDefault = false
      ov.mlpBiasDefault = false
      if (cfg.rope_theta != null) {
        ov.positional = 'rope'
      } else {
        ov.positional = 'relative_bias'
      }
      if (outerArch === 'Chronos2Model') {
        // Chronos-2 encodes variates with two self-attention blocks per layer (time + group attention).
        ov.extraAttnSublayers = 1
        ov.encoderHeadType = 'pooler'
      }
    }

    if (isFlorenceOrBart) {
      ov.intermediateKeys = ['decoder_ffn_dim', 'encoder_ffn_dim', 'd_ff']
      ov.normTypeDefault = 'layernorm'
      ov.normMode = cfg.normalize_before === true ? 'pre' : 'post'
      ov.attentionBiasDefault = true
      ov.mlpBiasDefault = true
      ov.isGatedMlp = false
      ov.positional = 'learned'
      ov.activation = String(cfg.activation_function ?? 'gelu')
      ov.heads = cfg.decoder_attention_heads ?? cfg.encoder_attention_heads ?? cfg.num_attention_heads
      ov.layers = cfg.decoder_layers ?? cfg.encoder_layers ?? cfg.num_hidden_layers
      ov.hidden = cfg.d_model ?? cfg.hidden_size
    }

    if (modality === 'encoder_decoder') {
      ov.headDimKeys = ['d_kv']
      const hidden = Number(cfg.d_model ?? cfg.hidden_size ?? ov.hidden ?? 512)
      const encLayers = Number(cfg.encoder_layers ?? cfg.num_hidden_layers ?? cfg.num_layers ?? ov.layers ?? 6)
      const decLayers = Number(cfg.num_decoder_layers ?? cfg.decoder_layers ?? cfg.num_hidden_layers ?? cfg.num_layers ?? ov.layers ?? 6)
      const encHeads = Number(cfg.encoder_attention_heads ?? cfg.num_heads ?? cfg.num_attention_heads ?? ov.heads ?? 8)
      const decHeads = Number(cfg.decoder_attention_heads ?? cfg.num_heads ?? cfg.num_attention_heads ?? ov.heads ?? encHeads)
      const encInter = Number(cfg.encoder_ffn_dim ?? cfg.d_ff ?? cfg.intermediate_size ?? hidden * 4)
      const decInter = Number(cfg.decoder_ffn_dim ?? cfg.d_ff ?? cfg.intermediate_size ?? encInter)
      ov.layers = decLayers
      ov.encoderDecoder = {
        encoder_layers: encLayers,
        decoder_layers: decLayers,
        encoder_hidden_size: hidden,
        decoder_hidden_size: hidden,
        encoder_heads: encHeads,
        decoder_heads: decHeads,
        encoder_kv_heads: Number(cfg.num_key_value_heads ?? encHeads),
        decoder_kv_heads: Number(cfg.num_key_value_heads ?? decHeads),
        encoder_intermediate_size: encInter,
        decoder_intermediate_size: decInter,
        relative_attention_num_buckets:
          typeof cfg.relative_attention_num_buckets === 'number' ? cfg.relative_attention_num_buckets : null,
        chronos: parseChronosConfig(cfg),
      }
    }

    return Object.keys(ov).length ? ov : null
  },
  matchesVision(vmt) {
    return vmt === 'davit'
  },
  applyVisionOverrides({ vmt, vcfg }) {
    if (vmt !== 'davit') return null
    const ov: VisionFamilyOverrides = {}
    const dims = Array.isArray(vcfg.dim_embed) ? vcfg.dim_embed.filter((x: unknown): x is number => typeof x === 'number') : [128, 256, 512, 1024]
    const depths = Array.isArray(vcfg.depths) ? vcfg.depths.filter((x: unknown): x is number => typeof x === 'number') : [1, 1, 9, 1]
    const heads = Array.isArray(vcfg.num_heads) ? vcfg.num_heads.filter((x: unknown): x is number => typeof x === 'number') : [4, 8, 16, 32]
    const totalDepth = sumNumericArray(depths) ?? 12
    const finalDim = lastNumeric(dims) ?? 1024
    const finalHeads = lastNumeric(heads) ?? 32
    const firstPatch = Array.isArray(vcfg.patch_size) ? vcfg.patch_size[0] : (vcfg.patch_size ?? 7)

    ov.hidden = finalDim
    ov.layers = totalDepth
    ov.heads = finalHeads
    ov.intermediateSize = finalDim * 4
    ov.patchSize = typeof firstPatch === 'number' ? firstPatch : 7
    ov.hasClsToken = false
    ov.positional = 'learned_abs'
    ov.normType = 'layernorm'
    ov.mlpType = 'mlp'
    ov.activation = 'gelu'
    ov.attentionBiasDefault = true
    ov.attentionMode = typeof vcfg.window_size === 'number' ? 'block_diagonal' : 'bidirectional'
    ov.stages = dims.map((dim, idx) => ({
      hidden: dim,
      layers: depths[idx] ?? 1,
      heads: heads[idx] ?? Math.max(1, Math.floor(dim / 32)),
    }))
    return ov
  },
  buildProjector({ mt, vision, textSpec, rawCfg }) {
    if (mt !== 'florence2') return null
    const inDim = vision.hidden_size
    const outDim = typeof rawCfg.projection_dim === 'number' ? rawCfg.projection_dim : textSpec.hidden_size
    const spec: ProjectorSpec = {
      kind: 'linear',
      in_dim: inDim,
      hidden_dim: null,
      out_dim: outDim,
      spatial_merge_size: 1,
      downsample_ratio: null,
      vision_feature_layer: null,
      vision_feature_select_strategy: null,
      tokens_per_image: vision.num_vision_tokens ?? 577,
      activation: null,
      has_norm: true,
      estimated_params: inDim * outDim + 2 * outDim,
    }
    return spec
  },
  tensorRules: [
    // T5 & Chronos Encoder blocks (including Chronos-2 Self/Group attention)
    {
      re: /^encoder\.block\.(\d+)\.layer\.\d+\.(?:SelfAttention|self_attention)\.(?:q|k|v|relative_attention_bias)\.weight$/,
      component: 'encoder',
      module: 'attention',
      category: 'attention',
      submodule: 'attn_qkv',
    },
    {
      re: /^encoder\.block\.(\d+)\.layer\.\d+\.(?:SelfAttention|self_attention)\.o\.weight$/,
      component: 'encoder',
      module: 'attention_o',
      category: 'attention',
      submodule: 'o_proj',
    },
    {
      re: /^encoder\.block\.(\d+)\.layer\.\d+\.(?:DenseReluDense|mlp)\.(?:wi|wi_0|wi_1|wo)\.weight$/,
      component: 'encoder',
      module: 'mlp',
      category: 'mlp',
      submodule: 'mlp',
    },
    {
      re: /^encoder\.block\.(\d+)\.layer\.0\.layer_norm\.weight$/,
      component: 'encoder',
      module: 'input_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^encoder\.block\.(\d+)\.layer\.[12]\.layer_norm\.weight$/,
      component: 'encoder',
      module: 'post_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^encoder\.final_layer_norm\.weight$/,
      component: 'encoder',
      module: 'final_norm',
      category: 'norm',
      submodule: 'norm',
    },

    // T5 & Chronos Decoder blocks (SelfAttention + EncDecAttention Cross-Attention + DenseReluDense)
    {
      re: /^decoder\.block\.(\d+)\.layer\.0\.SelfAttention\.(?:q|k|v|relative_attention_bias)\.weight$/,
      component: 'decoder',
      module: 'attention',
      category: 'attention',
      submodule: 'attn_qkv',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.0\.SelfAttention\.o\.weight$/,
      component: 'decoder',
      module: 'attention_o',
      category: 'attention',
      submodule: 'o_proj',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.1\.EncDecAttention\.(?:q|k|v|o|relative_attention_bias)\.weight$/,
      component: 'decoder',
      module: 'cross_attention',
      category: 'attention',
      submodule: 'cross_attn',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.2\.DenseReluDense\.(?:wi|wi_0|wi_1|wo)\.weight$/,
      component: 'decoder',
      module: 'mlp',
      category: 'mlp',
      submodule: 'mlp',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.0\.layer_norm\.weight$/,
      component: 'decoder',
      module: 'input_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.1\.layer_norm\.weight$/,
      component: 'decoder',
      module: 'cross_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^decoder\.block\.(\d+)\.layer\.2\.layer_norm\.weight$/,
      component: 'decoder',
      module: 'post_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^decoder\.final_layer_norm\.weight$/,
      component: 'decoder',
      module: 'final_norm',
      category: 'norm',
      submodule: 'norm',
    },

    // T5 / Chronos Shared Embedding & Patch I/O
    {
      re: /^(?:encoder\.embed_tokens|decoder\.embed_tokens|shared|language_model\.model\.(?:shared|encoder\.embed_tokens|decoder\.embed_tokens|encoder\.embed_positions|decoder\.embed_positions))\.(?:weight|bias)$/,
      component: 'text',
      module: 'embedding',
      category: 'embedding',
      submodule: 'token_embed',
    },
    {
      re: /^input_patch_embedding\..+\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'embedding',
      category: 'embedding',
      submodule: 'patch_input',
    },
    {
      re: /^output_patch_embedding\..+\.(?:weight|bias)$/,
      component: 'head',
      module: 'lm_head',
      category: 'head',
      submodule: 'forecast_head',
    },

    // Florence-2 DaViT Vision Tower & Image Projector
    {
      re: /^vision_tower\.convs\.(\d+)\.(?:proj|norm)\.(?:weight|bias)$/,
      component: 'vision',
      module: 'patch_embed',
      category: 'vision',
      submodule: 'davit_conv',
    },
    {
      re: /^vision_tower\.blocks\.(\d+)\.\d+\.(?:spatial_block|channel_block)\.(?:window_attn|channel_attn)\..+$/,
      component: 'vision',
      module: 'vision_attention',
      category: 'attention',
      submodule: 'davit_attn',
    },
    {
      re: /^vision_tower\.blocks\.(\d+)\.\d+\.(?:spatial_block|channel_block)\.ffn\..+$/,
      component: 'vision',
      module: 'vision_mlp',
      category: 'mlp',
      submodule: 'davit_mlp',
    },
    {
      re: /^vision_tower\.blocks\.(\d+)\.\d+\.(?:spatial_block|channel_block)\.cpe[12]?\..+$/,
      component: 'vision',
      module: 'vision_norm',
      category: 'norm',
      submodule: 'davit_cpe',
    },
    {
      re: /^(?:image_pos_embed|visual_temporal_embed)\..+$/,
      component: 'vision',
      module: 'vision_pos_embed',
      category: 'embedding',
      submodule: 'pos_embed',
    },
    {
      re: /^(?:image_projection|image_proj_norm(?:\.(?:weight|bias))?)$/,
      component: 'projector',
      module: 'projector',
      category: 'projector',
      submodule: 'linear_proj',
    },

    // Florence-2 / BART Encoder & Decoder Layers
    {
      re: /^(?:language_model\.model\.)?encoder\.layers\.(\d+)\.self_attn\.(?:q_proj|k_proj|v_proj)\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'attention',
      category: 'attention',
      submodule: 'attn_qkv',
    },
    {
      re: /^(?:language_model\.model\.)?encoder\.layers\.(\d+)\.self_attn\.out_proj\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'attention_o',
      category: 'attention',
      submodule: 'o_proj',
    },
    {
      re: /^(?:language_model\.model\.)?encoder\.layers\.(\d+)\.fc[12]\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'mlp',
      category: 'mlp',
      submodule: 'mlp',
    },
    {
      re: /^(?:language_model\.model\.)?encoder\.layers\.(\d+)\.self_attn_layer_norm\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'post_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^(?:language_model\.model\.)?encoder\.layers\.(\d+)\.final_layer_norm\.(?:weight|bias)$/,
      component: 'encoder',
      module: 'post_ffn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.self_attn\.(?:q_proj|k_proj|v_proj)\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'attention',
      category: 'attention',
      submodule: 'attn_qkv',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.self_attn\.out_proj\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'attention_o',
      category: 'attention',
      submodule: 'o_proj',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.encoder_attn\.(?:q_proj|k_proj|v_proj|out_proj)\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'cross_attention',
      category: 'attention',
      submodule: 'cross_attn',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.fc[12]\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'mlp',
      category: 'mlp',
      submodule: 'mlp',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.self_attn_layer_norm\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'post_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.encoder_attn_layer_norm\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'cross_attn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^(?:language_model\.model\.)?decoder\.layers\.(\d+)\.final_layer_norm\.(?:weight|bias)$/,
      component: 'decoder',
      module: 'post_ffn_norm',
      category: 'norm',
      submodule: 'norm',
    },
    {
      re: /^(?:language_model\.model\.)?(?:encoder|decoder)\.layernorm_embedding\.(?:weight|bias)$/,
      component: 'text',
      module: 'embedding',
      category: 'norm',
      submodule: 'embed_norm',
    },
    {
      re: /^language_model\.(?:lm_head\.weight|final_logits_bias)$/,
      component: 'head',
      module: 'lm_head',
      category: 'head',
      submodule: 'lm_head',
    },
  ],
}
