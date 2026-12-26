import { beforeEach, describe, expect, it } from 'vitest'
import llama3Fixture from '../../../../backend/tests/fixtures/llama3_8b.json'
import mllamaFixture from '../../../../backend/tests/fixtures/llama3_2_11b_vision.json'
import { parseConfig, verifySpecAgainstTensors } from '../../engine/spec'
import { clearLocalCheckpoints, registerLocalCheckpointFiles } from '../../engine/structural/localCheckpoint'
import { clearEvidenceCache, loadModelEvidence, probeLayerShardIntoEvidence } from '../evidence/loader'
import { compileModelScene } from '../compiler'
import type { TensorInfo } from '../../graph/types'
import { clearApiCache, fetchModelInventory } from '../../shared/api/api'

function makeStFile(name: string, tensors: Record<string, { dtype: string; shape: number[] }>): File {
  const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {}
  const bpe: Record<string, number> = { BF16: 2, F16: 2, F32: 4, I8: 1 }
  let offset = 0
  for (const [k, v] of Object.entries(tensors)) {
    const numel = v.shape.reduce((a, b) => a * b, 1)
    const size = numel * (bpe[v.dtype] ?? 2)
    header[k] = { dtype: v.dtype, shape: v.shape, data_offsets: [offset, offset + size] }
    offset += size
  }
  const encoded = new TextEncoder().encode(JSON.stringify(header))
  const out = new Uint8Array(8 + encoded.byteLength)
  new DataView(out.buffer).setBigUint64(0, BigInt(encoded.byteLength), true)
  out.set(encoded, 8)
  return new File([out], name)
}

function makeStPrefix(tensors: Record<string, { dtype: string; shape: number[] }>): Uint8Array<ArrayBuffer> {
  const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {}
  const bpe: Record<string, number> = { BF16: 2, F16: 2, F32: 4, I8: 1 }
  let offset = 0
  for (const [k, v] of Object.entries(tensors)) {
    const numel = v.shape.reduce((a, b) => a * b, 1)
    const size = numel * (bpe[v.dtype] ?? 2)
    header[k] = { dtype: v.dtype, shape: v.shape, data_offsets: [offset, offset + size] }
    offset += size
  }
  const encoded = new TextEncoder().encode(JSON.stringify(header))
  const out = new Uint8Array(new ArrayBuffer(8 + encoded.byteLength))
  new DataView(out.buffer).setBigUint64(0, BigInt(encoded.byteLength), true)
  out.set(encoded, 8)
  return out
}

describe('Regression suite for issues #106-#127 (frontend)', () => {
  beforeEach(() => {
    clearLocalCheckpoints()
    clearEvidenceCache()
    clearApiCache()
  })

  it('#106 flags incomplete local shards and preserves explicit tie_word_embeddings=false', async () => {
    const cfgFile = new File([JSON.stringify(llama3Fixture)], 'config.json')
    const part1 = makeStFile('part-00001-of-00002.safetensors', {
      'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [4096, 4096] },
    })
    const partialId = await registerLocalCheckpointFiles([cfgFile, part1])
    const partialEv = await loadModelEvidence(partialId)
    expect(partialEv.inventory.coverage.shardsNotInspected).toBe(1)
    expect(partialEv.inventory.coverage.confidence).toBe('partial')
    expect(partialEv.inventory.coverage.missingShards).toEqual(['part-00002-of-00002.safetensors'])
    const partialScene = compileModelScene(partialEv)
    expect(partialScene.archSpec.tied_embeddings).toBe(false)
    expect(partialScene.archSpec.verification?.status).toBe('partial')

    // Complete 2-of-2 shard set (with lm_head present)
    const part2 = makeStFile('part-00002-of-00002.safetensors', {
      'lm_head.weight': { dtype: 'BF16', shape: [128256, 4096] },
    })
    const fullId = await registerLocalCheckpointFiles([cfgFile, part1, part2])
    const fullEv = await loadModelEvidence(fullId)
    expect(fullEv.inventory.coverage.shardsNotInspected).toBe(0)
    expect(fullEv.inventory.coverage.confidence).toBe('verified')
  })

  it('#107 tracks failed Diffusers components separately and marks confidence partial', async () => {
    const unetBytes = makeStPrefix({
      'down_blocks.0.resnets.0.norm1.weight': { dtype: 'F16', shape: [320] },
    })
    const vaeBytes = makeStPrefix({
      'encoder.conv_in.weight': { dtype: 'F16', shape: [128, 3, 3, 3] },
    })
    const mkFetch = (vaeOk: boolean, includeOptionalDisabled = false): typeof fetch => (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/model_index.json')) {
        return Response.json({
          _class_name: 'StableDiffusionPipeline',
          unet: ['diffusers', 'UNet2DConditionModel'],
          vae: ['diffusers', 'AutoencoderKL'],
          ...(includeOptionalDisabled ? { safety_checker: [null, null] } : {}),
        })
      }
      if (url.endsWith('/unet/diffusion_pytorch_model.safetensors')) {
        return new Response(unetBytes, { status: 200, headers: { 'Content-Length': String(unetBytes.byteLength) } })
      }
      if (vaeOk && url.endsWith('/vae/diffusion_pytorch_model.safetensors')) {
        return new Response(vaeBytes, { status: 200, headers: { 'Content-Length': String(vaeBytes.byteLength) } })
      }
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const partial = await loadModelEvidence('test/diffusers-missing-vae', { fetchFn: mkFetch(false, true) })
    expect(partial.inventory.coverage.confidence).toBe('partial')
    expect(partial.inventory.coverage.failedComponents).toEqual(['vae'])
    expect(partial.inventory.coverage.disabledComponents).toEqual(['safety_checker'])
    expect(partial.inventory.coverage.shardsNotInspected).toBe(0)
    expect(partial.inventory.note).toMatch(/vae/i)

    const full = await loadModelEvidence('test/diffusers-full', { fetchFn: mkFetch(true, true) })
    expect(full.inventory.coverage.confidence).toBe('verified')
    expect(full.inventory.coverage.failedComponents).toBeUndefined()
    expect(full.inventory.coverage.disabledComponents).toEqual(['safety_checker'])
  })

  it('#110 rejects impossible 1x1 Llama q_proj and accepts valid GQA/fused projections', () => {
    const baseSpec = () => parseConfig(llama3Fixture, 'meta-llama/Meta-Llama-3-8B')
    const badTensor: TensorInfo = {
      name: 'model.layers.0.self_attn.q_proj.weight',
      shape: [1, 1],
      dtype: 'F16',
      numel: 1,
      bytes: 2,
      shard: 'model.safetensors',
      layer: 0,
      module: 'q_proj',
      category: 'attention',
      expert: null,
      is_verified_shape: true,
    }
    const badSpec = baseSpec()
    const badRes = verifySpecAgainstTensors(badSpec, [badTensor])
    expect(badRes.status).toBe('mismatch')
    expect(badRes.issues.some(i => i.code === 'attn_proj_shape')).toBe(true)

    const goodTensors: TensorInfo[] = [
      { ...badTensor, shape: [4096, 4096], numel: 4096 * 4096 },
      { ...badTensor, name: 'model.layers.0.self_attn.k_proj.weight', module: 'k_proj', shape: [1024, 4096], numel: 1024 * 4096 },
      { ...badTensor, name: 'model.layers.0.self_attn.v_proj.weight', module: 'v_proj', shape: [1024, 4096], numel: 1024 * 4096 },
      { ...badTensor, name: 'model.layers.0.self_attn.o_proj.weight', module: 'o_proj', shape: [4096, 4096], numel: 4096 * 4096 },
    ]
    expect(verifySpecAgainstTensors(baseSpec(), goodTensors).status).toBe('verified')

    const fusedGood: TensorInfo = {
      ...badTensor,
      name: 'model.layers.0.self_attn.qkv_proj.weight',
      module: 'attention_qkv_fused',
      shape: [6144, 4096],
      numel: 6144 * 4096,
    }
    expect(verifySpecAgainstTensors(baseSpec(), [fusedGood]).status).toBe('verified')
  })

  it('#111 excludes pure Mamba and mixed SSM layers from growing KV cache bytes', () => {
    const mamba = parseConfig({
      model_type: 'mamba',
      hidden_size: 768,
      num_hidden_layers: 24,
      vocab_size: 50280,
      state_size: 16,
      expand: 2,
    }, 'state-spaces/mamba-130m')
    expect(mamba.kv_cache_per_token_bytes).toBe(0)
    expect(mamba.kv_cache_note).toMatch(/recurrent/i)

    const jamba = parseConfig({
      model_type: 'jamba',
      hidden_size: 4096,
      intermediate_size: 14336,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      vocab_size: 65536,
      attn_layer_period: 8,
      attn_layer_offset: 4,
    }, 'ai21labs/jamba-test')
    // 4 attention layers (4, 12, 20, 28) * 2 * 8 * 128 * 2 = 16,384 B/tok
    expect(jamba.kv_cache_per_token_bytes).toBe(16384)
  })

  it('#118 suppresses incomplete text totals when required config dims are missing and fills from tensors', async () => {
    const minimal = parseConfig({ model_type: 'llama', hidden_size: 512, num_hidden_layers: 4 }, 'minimal-llama')
    expect(minimal.attention.num_heads).toBe(0)
    expect(minimal.intermediate_size).toBe(0)
    expect(minimal.total_params).toBe(0)
    expect(minimal.kv_cache_per_token_bytes).toBe(0)
    expect(minimal.param_source).toBe('unknown')
    expect(minimal.missing_dims).toEqual(expect.arrayContaining(['num_attention_heads', 'intermediate_size', 'vocab_size']))

    // When only head count is supplied (heads cannot be inferred uniquely from square q_proj), SafeTensors fills missing vocab & FFN dims.
    const cfgFile = new File([JSON.stringify({ model_type: 'llama', hidden_size: 512, num_hidden_layers: 4, num_attention_heads: 4 })], 'config.json')
    const fullShard = makeStFile('model.safetensors', {
      'model.embed_tokens.weight': { dtype: 'BF16', shape: [1000, 512] },
      'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [512, 512] },
      'model.layers.0.self_attn.k_proj.weight': { dtype: 'BF16', shape: [256, 512] },
      'model.layers.0.self_attn.v_proj.weight': { dtype: 'BF16', shape: [256, 512] },
      'model.layers.0.self_attn.o_proj.weight': { dtype: 'BF16', shape: [512, 512] },
      'model.layers.0.mlp.gate_proj.weight': { dtype: 'BF16', shape: [1024, 512] },
      'model.layers.0.mlp.up_proj.weight': { dtype: 'BF16', shape: [1024, 512] },
      'model.layers.0.mlp.down_proj.weight': { dtype: 'BF16', shape: [512, 1024] },
    })
    const localId = await registerLocalCheckpointFiles([cfgFile, fullShard])
    const fused = compileModelScene(await loadModelEvidence(localId))
    expect(fused.archSpec.vocab_size).toBe(1000)
    expect(fused.archSpec.intermediate_size).toBe(1024)
    expect(fused.archSpec.missing_dims).toBeUndefined()
    expect(fused.archSpec.total_params).toBeGreaterThan(0)
  })

  it('#119 & #120 preserve component namespace and probe ALL missing shards for a layer', async () => {
    const shardA = makeStPrefix({ 'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [128, 128] } })
    const shardB = makeStPrefix({ 'model.layers.0.self_attn.k_proj.weight': { dtype: 'BF16', shape: [64, 128] } })
    const shardC = makeStPrefix({ 'model.layers.0.self_attn.v_proj.weight': { dtype: 'BF16', shape: [64, 128] } })
    const hits: string[] = []
    const fetchFn: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/model_index.json')) return Response.json({ _class_name: 'FluxPipeline', unet: ['diffusers', 'UNet'] })
      if (url.endsWith('/unet/model.safetensors.index.json')) {
        return Response.json({
          weight_map: {
            'model.layers.0.self_attn.q_proj.weight': 'a.safetensors',
            'model.layers.0.self_attn.k_proj.weight': 'b.safetensors',
            'model.layers.0.self_attn.v_proj.weight': 'c.safetensors',
          },
        })
      }
      hits.push(url)
      if (url.endsWith('/unet/a.safetensors')) return new Response(shardA, { status: 200, headers: { 'Content-Length': String(shardA.byteLength) } })
      if (url.endsWith('/unet/b.safetensors')) return new Response(shardB, { status: 200, headers: { 'Content-Length': String(shardB.byteLength) } })
      if (url.endsWith('/unet/c.safetensors')) return new Response(shardC, { status: 200, headers: { 'Content-Length': String(shardC.byteLength) } })
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const initial = await loadModelEvidence('test/three-shard-unet', { fetchFn })
    expect(initial.probedShards).toEqual(['unet/a.safetensors'])
    const updated = await probeLayerShardIntoEvidence(initial, 0, { fetchFn })
    expect(updated.probedShards.sort()).toEqual(['unet/a.safetensors', 'unet/b.safetensors', 'unet/c.safetensors'])
    expect(updated.tensorMeta['unet.model.layers.0.self_attn.k_proj.weight']?.shape).toEqual([64, 128])
    expect(updated.tensorMeta['unet.model.layers.0.self_attn.v_proj.weight']?.shape).toEqual([64, 128])
    expect(updated.tensorMeta['model.layers.0.self_attn.k_proj.weight']).toBeUndefined()

    // Ensure no redundant reads once all shards are probed
    const before = hits.length
    const again = await probeLayerShardIntoEvidence(updated, 0, { fetchFn })
    expect(again).toBe(updated)
    expect(hits.length).toBe(before)
  })

  it('#121 probes text and vision stacks separately even at the same layer index', async () => {
    const sText = makeStPrefix({ 'model.layers.2.self_attn.q_proj.weight': { dtype: 'BF16', shape: [64, 64] } })
    const sVis = makeStPrefix({ 'visual.blocks.2.attn.qkv.weight': { dtype: 'BF16', shape: [192, 64] } })
    const sInit = makeStPrefix({ 'model.embed_tokens.weight': { dtype: 'BF16', shape: [100, 64] } })
    const fetchFn: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/config.json')) {
        return Response.json({ model_type: 'qwen2_vl', hidden_size: 64, num_hidden_layers: 4, num_attention_heads: 4, intermediate_size: 128, vocab_size: 100 })
      }
      if (url.endsWith('/model.safetensors.index.json')) {
        return Response.json({
          weight_map: {
            'model.embed_tokens.weight': 'embed.safetensors',
            'model.layers.2.self_attn.q_proj.weight': 'text2.safetensors',
            'visual.blocks.2.attn.qkv.weight': 'vis2.safetensors',
          },
        })
      }
      if (url.endsWith('/embed.safetensors')) return new Response(sInit, { status: 200, headers: { 'Content-Length': String(sInit.byteLength) } })
      if (url.endsWith('/text2.safetensors')) return new Response(sText, { status: 200, headers: { 'Content-Length': String(sText.byteLength) } })
      if (url.endsWith('/vis2.safetensors')) return new Response(sVis, { status: 200, headers: { 'Content-Length': String(sVis.byteLength) } })
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const origFetch = globalThis.fetch
    globalThis.fetch = fetchFn
    try {
      const initEv = await loadModelEvidence('test/vlm-stack-split', { maxProbeShards: 1, fetchFn })
      const textOnly = await probeLayerShardIntoEvidence(initEv, 2, { stack: 'text', fetchFn })
      expect(textOnly.tensorMeta['model.layers.2.self_attn.q_proj.weight']?.shape).toEqual([64, 64])
      expect(textOnly.tensorMeta['visual.blocks.2.attn.qkv.weight']).toBeUndefined()

      const withVis = await probeLayerShardIntoEvidence(textOnly, 2, { stack: 'vision', fetchFn })
      expect(withVis.tensorMeta['visual.blocks.2.attn.qkv.weight']?.shape).toEqual([192, 64])

      // Also verify api cache distinguishes text vs vision at same layer index
      clearApiCache()
      const tInv = await fetchModelInventory('test/vlm-stack-split', undefined, 2, 'main', 'text')
      const vInv = await fetchModelInventory('test/vlm-stack-split', undefined, 2, 'main', 'vision')
      expect(tInv.available && vInv.available).toBe(true)
    } finally {
      globalThis.fetch = origFetch
    }
  })

  it('#124 discovers adapter_model.safetensors and custom single-file SafeTensors via HF siblings', async () => {
    const adapterBytes = makeStPrefix({ 'base_model.model.layers.0.self_attn.q_proj.lora_A.weight': { dtype: 'F16', shape: [8, 64] } })
    const customBytes = makeStPrefix({ 'model.embed_tokens.weight': { dtype: 'BF16', shape: [100, 64] } })

    const adapterFetch: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/adapter_config.json')) return Response.json({ peft_type: 'LORA', r: 8 })
      if (url.includes('/api/models/')) return Response.json({ siblings: [{ rfilename: 'adapter_config.json' }, { rfilename: 'adapter_model.safetensors' }] })
      if (url.endsWith('/adapter_model.safetensors')) return new Response(adapterBytes, { status: 200, headers: { 'Content-Length': String(adapterBytes.byteLength) } })
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const adapterEv = await loadModelEvidence('test/peft-adapter', { fetchFn: adapterFetch })
    expect(adapterEv.inventory.available).toBe(true)
    expect(adapterEv.tensorMeta['base_model.model.layers.0.self_attn.q_proj.lora_A.weight']?.shape).toEqual([8, 64])

    const customFetch: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/config.json')) return Response.json({ model_type: 'llama', hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4, intermediate_size: 128, vocab_size: 100 })
      if (url.includes('/api/models/')) return Response.json({ siblings: [{ rfilename: 'config.json' }, { rfilename: 'custom.safetensors' }] })
      if (url.endsWith('/custom.safetensors')) return new Response(customBytes, { status: 200, headers: { 'Content-Length': String(customBytes.byteLength) } })
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const customEv = await loadModelEvidence('test/custom-name', { fetchFn: customFetch })
    expect(customEv.inventory.available).toBe(true)
    expect(customEv.tensorMeta['model.embed_tokens.weight']?.shape).toEqual([100, 64])
  })

  it('#125 fetches modules.json even when root config.json defines hidden_size', async () => {
    const modelBytes = makeStPrefix({ 'embeddings.word_embeddings.weight': { dtype: 'F32', shape: [100, 64] } })
    const fetchFn: typeof fetch = (async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/1_Pooling/config.json')) return Response.json({ pooling_mode_mean_tokens: true })
      if (url.endsWith('/modules.json')) return Response.json([{ idx: 0, name: '0', path: '', type: 'sentence_transformers.models.Transformer' }, { idx: 1, name: '1', path: '1_Pooling', type: 'sentence_transformers.models.Pooling' }])
      if (url.endsWith('/config.json')) return Response.json({ model_type: 'bert', hidden_size: 64, num_hidden_layers: 2, num_attention_heads: 4, intermediate_size: 128, vocab_size: 100 })
      if (url.endsWith('/model.safetensors')) return new Response(modelBytes, { status: 200, headers: { 'Content-Length': String(modelBytes.byteLength) } })
      return new Response(null, { status: 404 })
    }) as typeof fetch

    const ev = await loadModelEvidence('test/st-with-hidden', { fetchFn })
    expect(ev.modulesJson).toHaveLength(2)
    expect(ev.subConfigs['1_Pooling']).toEqual({ pooling_mode_mean_tokens: true })
    expect(ev.inventory.available).toBe(true)
  })

  it('#126 separates quantized I8 weight dtype from assumed runtime BF16 KV cache dtype', () => {
    const spec = parseConfig(llama3Fixture, 'meta-llama/Meta-Llama-3-8B')
    const i8K: TensorInfo = {
      name: 'model.layers.0.self_attn.k_proj.weight',
      shape: [1024, 4096],
      dtype: 'I8',
      numel: 1024 * 4096,
      bytes: 1024 * 4096,
      shard: 'model.safetensors',
      layer: 0,
      module: 'k_proj',
      category: 'attention',
      expert: null,
      is_verified_shape: true,
    }
    verifySpecAgainstTensors(spec, [i8K])
    expect(spec.checkpoint_dtype).toBe('I8')
    expect(spec.kv_cache_dtype).toBe('BF16')
    expect(spec.kv_cache_dtype_assumed).toBe(true)
    expect(spec.kv_cache_per_token_bytes).toBe(131072)
  })

  it('#127 excludes Mllama static cross-attention layers from growing text KV cache', () => {
    const mllama = parseConfig(mllamaFixture, 'meta-llama/Llama-3.2-11B-Vision')
    // 40 text layers - 8 cross_attention_layers = 32 self-attention layers * 2 * 8 * 128 * 2 = 131,072 B/tok
    expect(mllama.kv_cache_per_token_bytes).toBe(131072)
    expect(mllama.kv_cache_note).toMatch(/cross-attention/i)
  })
})
