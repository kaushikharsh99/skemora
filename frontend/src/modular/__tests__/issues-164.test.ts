import { beforeAll, describe, expect, it } from 'vitest'
import {
  classifyDomainArchitecture,
  compileModelScene,
  createEvidenceFromFixtures,
  defineArchitecture,
  getAllCatalogSubfamilies,
  matchDeclarativeArchitecture,
  preloadAllSubfamilies,
  preloadAtlasBuilder,
} from '../index'
import { inferSpecializedComponentKind } from '../blocks/specialized/detect'
import { computeVaeLatentChannels, detectVae, inferVaeComponentKind } from '../blocks/vae/detect'

describe('Issue #164: classifier hijacks, grammar collision, regex safety, and detector boundaries', () => {
  beforeAll(async () => {
    await preloadAllSubfamilies()
    await preloadAtlasBuilder()
  })

  it('routes model_type: "glm" to text LLM instead of classical_ml.linear_glm', () => {
    const glm = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'glm',
        hidden_size: 4096,
        num_hidden_layers: 28,
        num_attention_heads: 32,
        vocab_size: 50304,
      },
      modelId: 'THUDM/glm-10b',
    })
    expect(glm.classification.domainFamily).toBe('text')
    expect(glm.classification.subfamilyId).toBe('text.causal_dense_llm')

    const linearGlm = classifyDomainArchitecture({
      rawConfig: { model_type: 'statsmodels_glm' },
      modelId: 'demo/statsmodels-glm-risk',
    })
    expect(linearGlm.classification.domainFamily).toBe('classical_ml')
    expect(linearGlm.classification.subfamilyId).toBe('classical_ml.linear_glm')
  })

  it('does not hijack unrecognized configs via single generic configKeys', () => {
    // Bare encoder_layers + decoder_layers must not route to audio.asr_seq2seq
    const seq2seqText = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'custom_seq2seq_xyz',
        is_encoder_decoder: true,
        d_model: 512,
        encoder_layers: 6,
        decoder_layers: 6,
      },
      modelId: 'demo/custom-seq2seq',
    })
    expect(seq2seqText.classification.domainFamily).toBe('text')

    // Bare sample_size must not route to audio.diffusion_latent_and_dit
    const imgDiff = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'custom_img_diff_xyz',
        sample_size: 64,
        hidden_size: 768,
        num_hidden_layers: 12,
      },
      modelId: 'demo/custom-img-diff',
    })
    expect(imgDiff.classification.domainFamily).not.toBe('audio')

    // Bare mask_token_id must not route to bio_omics.protein_language_model
    const maskedLm = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'custom_mlm_xyz',
        mask_token_id: 103,
        hidden_size: 768,
        num_hidden_layers: 12,
      },
      modelId: 'demo/custom-mlm',
    })
    expect(maskedLm.classification.domainFamily).toBe('text')

    // Audio codec conjunction matches when both num_quantizers and sampling_rate are present,
    // while bare num_quantizers does not hijack unknown vision configs into audio
    const audioCodec = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'custom_audio_codec_xyz',
        num_quantizers: 8,
        sampling_rate: 24000,
      },
      modelId: 'demo/custom-audio-codec',
    })
    expect(audioCodec.classification.subfamilyId).toBe('audio.neural_codec_rvq_fsq')

    const vqImage = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'custom_vq_img_xyz',
        num_quantizers: 4,
        quant_conv: true,
      },
      modelId: 'demo/custom-vq-img',
    })
    expect(vqImage.classification.subfamilyId).toBe('vision.image_tokenizer_vq')
  })

  it('routes modernbert-decoder, qwen3_5_moe, text-only qwen4_moe, pixtral, and qwen_vl cleanly', () => {
    const modernBertDec = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'modernbert-decoder',
        hidden_size: 768,
        num_hidden_layers: 22,
        num_attention_heads: 12,
      },
      modelId: 'answerdotai/ModernBERT-Decoder',
    })
    expect(modernBertDec.classification.subfamilyId).toBe('text.causal_dense_llm')

    const qwen35Moe = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'qwen3_5_moe',
        hidden_size: 2048,
        num_hidden_layers: 40,
        num_attention_heads: 16,
        num_experts: 256,
      },
      modelId: 'Qwen/Qwen3.5-35B-A3B',
    })
    expect(qwen35Moe.classification.subfamilyId).toBe('text.hybrid_linear_attention')

    const qwen4Text = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'qwen4_moe',
        hidden_size: 4096,
        num_hidden_layers: 32,
        num_attention_heads: 32,
      },
      modelId: 'Qwen/Qwen4-MoE-Text',
    })
    expect(qwen4Text.classification.domainFamily).toBe('text')
    expect(qwen4Text.classification.subfamilyId).toBe('text.hybrid_linear_attention')

    const qwen4Vlm = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'qwen4_moe',
        vision_config: { hidden_size: 1152, depth: 27 },
        text_config: { hidden_size: 4096, num_hidden_layers: 32 },
      },
      modelId: 'Qwen/Qwen4-MoE-VL',
    })
    expect(qwen4Vlm.classification.domainFamily).toBe('multimodal')
    expect(qwen4Vlm.classification.subfamilyId).toBe('multimodal.spatial_merger_vlm')

    const pixtralEnc = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'pixtral',
        hidden_size: 1024,
        num_hidden_layers: 24,
      },
      modelId: 'mistralai/Pixtral-Vision-Encoder',
    })
    expect(pixtralEnc.classification.domainFamily).toBe('vision')
    expect(pixtralEnc.classification.subfamilyId).toBe('vision.isotropic_vit')

    const pixtralVlm = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'pixtral',
        vision_config: { hidden_size: 1024 },
        text_config: { hidden_size: 5120 },
      },
      modelId: 'mistralai/Pixtral-12B',
    })
    expect(pixtralVlm.classification.domainFamily).toBe('multimodal')

    const qwenVlEnc = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'qwen_vl',
        hidden_size: 1664,
        num_hidden_layers: 48,
      },
      modelId: 'Qwen/Qwen-VL-Vision',
    })
    expect(qwenVlEnc.classification.domainFamily).toBe('vision')
    expect(qwenVlEnc.classification.subfamilyId).toBe('vision.windowed_plus_global_vit')

    const qwenVl = classifyDomainArchitecture({
      rawConfig: {
        model_type: 'qwen_vl',
        vision_config: { hidden_size: 1664 },
        text_config: { hidden_size: 4096 },
      },
      modelId: 'Qwen/Qwen-VL-Chat',
    })
    expect(qwenVl.classification.domainFamily).toBe('multimodal')
  })

  it('has unique modelTypes and diffusersClasses across all 268 subfamilies', () => {
    const subs = getAllCatalogSubfamilies()
    const seenMt = new Map<string, string>()
    const seenDc = new Map<string, string>()
    for (const s of subs) {
      for (const mt of s.modelTypes ?? []) {
        const k = mt.toLowerCase()
        expect(seenMt.has(k), `duplicate modelType '${mt}': ${seenMt.get(k)} vs ${s.id}`).toBe(false)
        seenMt.set(k, s.id)
      }
      for (const dc of s.diffusersClasses ?? []) {
        const k = dc.toLowerCase()
        expect(seenDc.has(k), `duplicate diffusersClass '${dc}': ${seenDc.get(k)} vs ${s.id}`).toBe(false)
        seenDc.set(k, s.id)
      }
    }
  })

  it('does not route config-less DeltaNet/Mamba conv1d checkpoints to vision in Rung 5', () => {
    const ssm = classifyDomainArchitecture({
      rawConfig: {},
      modelId: 'unknown/deltanet-checkpoint',
      tensors: [
        {
          name: 'model.layers.0.linear_attn.conv1d.weight',
          dtype: 'BF16',
          shape: [2048, 1, 4],
          numel: 8192,
          bytes: 16384,
          shard: 'model.safetensors',
          layer: 0,
          module: 'linear_attn',
          category: 'weight',
          expert: null,
          is_verified_shape: true,
        },
        {
          name: 'model.layers.0.ssm.conv1.weight',
          dtype: 'BF16',
          shape: [2048, 1, 4],
          numel: 8192,
          bytes: 16384,
          shard: 'model.safetensors',
          layer: 0,
          module: 'ssm',
          category: 'weight',
          expert: null,
          is_verified_shape: true,
        },
      ],
    })
    expect(ssm.classification.domainFamily).not.toBe('vision')

    const resnet = classifyDomainArchitecture({
      rawConfig: {},
      modelId: 'unknown/resnet-checkpoint',
      tensors: [
        {
          name: 'conv1.weight',
          dtype: 'F32',
          shape: [64, 3, 7, 7],
          numel: 9408,
          bytes: 37632,
          shard: 'model.safetensors',
          layer: null,
          module: 'conv1',
          category: 'weight',
          expert: null,
          is_verified_shape: true,
        },
      ],
    })
    expect(resnet.classification.domainFamily).toBe('vision')
  })

  it('prevents DeepSeek-V3 and GLM-4.5 from hijacking QWEN4_HYBRID_MTP_ARCH and handles invalid grammar regexes safely', () => {
    const deepseek = createEvidenceFromFixtures({
      repoId: 'deepseek-ai/DeepSeek-V3',
      rawConfig: { model_type: 'deepseek_v3', hidden_size: 7168, num_hidden_layers: 61 },
      weightMap: { 'model.layers.61.mtp.proj.weight': 's1.safetensors' },
    })
    expect(matchDeclarativeArchitecture(deepseek)).toBeNull()

    const glm45 = createEvidenceFromFixtures({
      repoId: 'zai-org/GLM-4.5',
      rawConfig: { model_type: 'glm4_moe', hidden_size: 5120, num_hidden_layers: 92 },
      weightMap: { 'model.layers.92.mtp.enorm.weight': 's1.safetensors' },
    })
    expect(matchDeclarativeArchitecture(glm45)).toBeNull()

    // Invalid regex in defineArchitecture must not throw during match
    defineArchitecture({
      id: 'test-invalid-regex-164',
      displayName: 'Invalid Regex Safety Test',
      familyId: 'text',
      solverId: 'cycle',
      match: {
        modelTypes: ['never_match_invalid_re_164'],
        requiredTensors: ['[unclosed'],
        forbiddenTensors: ['(also-unclosed'],
        optionalTensors: ['*bad'],
      },
      backbone: { blocks: ['block.attention'] },
    })
    const probe = createEvidenceFromFixtures({
      repoId: 'test/invalid-re',
      rawConfig: { model_type: 'never_match_invalid_re_164', hidden_size: 64, num_hidden_layers: 2 },
      weightMap: { 'model.layers.0.weight': 's1.safetensors' },
    })
    expect(() => matchDeclarativeArchitecture(probe)).not.toThrow()
    expect(matchDeclarativeArchitecture(probe)).toBeNull()
  })

  it('uses word-bounded node-local matching in specialized/vae detectors and reads latent_channels from config', () => {
    const baseNode = { id: 'layer_0', label: '', badge: '', summary: '', opKind: 'mlp' as const }
    expect(inferSpecializedComponentKind({ ...baseNode, label: 'Gated Linear Unit', summary: 'gather inputs' }, 'text', 'graph.gnn_fake')).toBeNull()
    expect(inferSpecializedComponentKind({ ...baseNode, label: 'Feature Extraction', summary: 'pairwise interaction' }, 'text', 'robotics_control.vla')).toBeNull()
    expect(inferSpecializedComponentKind({ ...baseNode, label: 'Internal Binary State' }, 'text', 'bio_omics.rna')).toBeNull()
    expect(inferSpecializedComponentKind({ ...baseNode, label: 'Head Split Projection' }, 'text', 'tabular.tree')).toBeNull()
    expect(inferSpecializedComponentKind({ ...baseNode, id: 'gat_layer', label: 'GAT Conv' }, 'text')).toBe('graph_mp')
    expect(inferSpecializedComponentKind({ ...baseNode, id: 'policy_head', label: 'Action Head' }, 'text')).toBe('action_policy')

    expect(inferVaeComponentKind({ ...baseNode, id: 'vae_dec', label: 'VAE Decoder', summary: 'sequence inference frequency' }, 'vision.vae_encoder')).toBe('vae_decoder')
    expect(inferVaeComponentKind({ ...baseNode, id: 'vae_encoder', label: 'VAE Downsampler' })).toBe('vae_encoder')

    expect(computeVaeLatentChannels({ latent_channels: 16 })).toBe(16)
    expect(computeVaeLatentChannels({ latent_channels: 32 })).toBe(32)
    expect(computeVaeLatentChannels({})).toBeNull()

    const cogEv = createEvidenceFromFixtures({
      repoId: 'THUDM/CogVideoX-2b',
      modelIndex: {
        _class_name: 'CogVideoXPipeline',
        vae: ['diffusers', 'AutoencoderKLCogVideoX'],
      },
      subConfigs: {
        vae: { block_out_channels: [128, 256, 256, 512], latent_channels: 16 },
      },
      weightMap: { 'vae.decoder.conv_out.weight': 'v.safetensors' },
    })
    const cogScene = compileModelScene(cogEv)
    expect(cogScene.archSpec.vae_latent_channels).toBe(16)
    expect(detectVae({ spec: cogScene.archSpec })?.latentChannels).toBe(16)

    // Unknown name containing 'flux' without latent_channels config should NOT guess 16
    const fluxNoCfg = createEvidenceFromFixtures({
      repoId: 'demo/flux-named-4ch',
      modelIndex: {
        _class_name: 'StableDiffusionPipeline',
        vae: ['diffusers', 'AutoencoderKL'],
      },
      subConfigs: {
        vae: { block_out_channels: [128, 256, 512, 512] },
      },
      weightMap: { 'vae.decoder.conv_out.weight': 'v.safetensors' },
    })
    const fluxScene = compileModelScene(fluxNoCfg)
    expect(detectVae({ spec: fluxScene.archSpec })?.latentChannels).toBe(4)

    // High-channel video VAE (e.g. LTX / Sana 32ch or 128ch) preserves exact config latent_channels
    const ltxEv = createEvidenceFromFixtures({
      repoId: 'Lightricks/LTX-Video',
      modelIndex: {
        _class_name: 'LTXPipeline',
        vae: ['diffusers', 'AutoencoderKLLTXVideo'],
      },
      subConfigs: {
        vae: { block_out_channels: [128, 256, 512, 1024], latent_channels: 128 },
      },
      weightMap: { 'vae.decoder.conv_out.weight': 'v.safetensors' },
    })
    expect(detectVae({ spec: compileModelScene(ltxEv).archSpec })?.latentChannels).toBe(128)
  })
})
