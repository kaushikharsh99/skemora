import { describe, expect, it, beforeAll, beforeEach } from 'vitest'
import { clearApiCache, fetchCompiledScene, fetchModelInventory, generateDiagramSvg } from '../../shared/api/api'
import {
  compileModelScene, createEvidenceFromFixtures, loadModelEvidence, parseBlockSchedule,
  preloadAtlasBuilder, probeLayerShardIntoEvidence,
} from '../index'

function makeStHeaderBytes(headerObj: Record<string, { dtype: string; shape: number[] }>): ArrayBuffer {
  const rawObj: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(headerObj)) {
    rawObj[k] = { dtype: v.dtype, shape: v.shape, data_offsets: [0, 64] }
  }
  const jsonBytes = new TextEncoder().encode(JSON.stringify(rawObj))
  const out = new Uint8Array(8 + jsonBytes.byteLength)
  new DataView(out.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true)
  out.set(jsonBytes, 8)
  return out.buffer
}

describe('Milestone 1: Unified ModelEvidence + BlockScheduleIR + CompiledModelScene', () => {
  beforeAll(async () => {
    await preloadAtlasBuilder()
  })
  beforeEach(() => {
    clearApiCache()
  })

  it('detects uniform, staged_warmup, and periodic_cycle BlockScheduleIR accurately', () => {
    const denseMap: Record<string, string> = {}
    for (let i = 0; i < 4; i++) {
      denseMap[`model.layers.${i}.self_attn.q_proj.weight`] = 's1'
      denseMap[`model.layers.${i}.mlp.gate_proj.weight`] = 's1'
    }
    expect(parseBlockSchedule(denseMap).pattern).toBe('uniform')

    const stagedMap: Record<string, string> = {}
    for (let i = 0; i < 3; i++) {
      stagedMap[`model.layers.${i}.self_attn.kv_a_proj_with_mqa.weight`] = 's1'
      stagedMap[`model.layers.${i}.mlp.gate_proj.weight`] = 's1'
    }
    for (let i = 3; i < 7; i++) {
      stagedMap[`model.layers.${i}.self_attn.kv_a_proj_with_mqa.weight`] = 's2'
      stagedMap[`model.layers.${i}.mlp.experts.0.gate_proj.weight`] = 's2'
      stagedMap[`model.layers.${i}.mlp.experts.255.gate_proj.weight`] = 's2'
    }
    const staged = parseBlockSchedule(stagedMap)
    expect(staged.pattern).toBe('staged_warmup')
    expect(staged.densePrefixCount).toBe(3)
    expect(staged.variants.length).toBe(2)

    const periodicMap: Record<string, string> = {}
    for (let i = 0; i < 8; i++) {
      const isAttn = i % 4 === 3
      periodicMap[`model.layers.${i}.${isAttn ? 'self_attn.q_proj' : 'linear_attn.in_proj'}.weight`] = 's1'
      periodicMap[`model.layers.${i}.mlp.gate_proj.weight`] = 's1'
    }
    const periodic = parseBlockSchedule(periodicMap)
    expect(periodic.pattern).toBe('periodic_cycle')
    expect(periodic.cyclePeriod).toBe(4)
  })

  it.each(['missing', 'invalid', 'complete', 'scalar'])('checks every indexed shape in an inspected shard (%s)', async mode => {
    const q = 'model.layers.0.self_attn.q_proj.weight'
    const k = 'model.layers.0.self_attn.k_proj.weight'
    const shard = 'weights.safetensors'
    const weight_map = { [q]: shard, [k]: shard }
    const meta = { dtype: 'F32', shape: [4, 4] }
    const shape = mode === 'scalar' ? [] : mode === 'invalid' ? [-1, 4] : meta.shape
    const bytes = makeStHeaderBytes({
      [q]: meta,
      ...(mode === 'missing' ? {} : { [k]: { ...meta, shape } }),
    })
    const fetchFn: typeof fetch = async (input, init) => {
      const url = String(input)
      if (url.endsWith('/config.json')) {
        return Response.json({ model_type: 'llama', hidden_size: 4, num_attention_heads: 1,
          num_hidden_layers: 1, intermediate_size: 8, vocab_size: 16 })
      }
      if (url.endsWith('/model.safetensors.index.json')) return Response.json({ weight_map })
      if (url.endsWith(shard)) {
        const range = (init?.headers as Record<string, string>)?.Range
        return new Response(range === 'bytes=0-7' ? bytes.slice(0, 8) : bytes.slice(8), { status: 206 })
      }
      return new Response(null, { status: 404 })
    }
    const evidence = await loadModelEvidence('test/indexed', { fetchFn })
    const { coverage } = evidence.inventory
    const complete = mode === 'complete' || mode === 'scalar'
    const elements = mode === 'scalar' ? 1 : 16
    expect(coverage.shardsNotInspected).toBe(0)
    expect(coverage.tensorsWithVerifiedShapes).toBe(complete ? 2 : 1)
    expect(coverage.confidence).toBe(complete ? 'verified' : 'partial')
    expect(evidence.inventory.tensors.find(t => t.name === k)?.numel).toBe(complete ? elements : null)
    if (!complete) expect(evidence.inventory.note).toContain(k)
    const spec = compileModelScene(evidence).archSpec
    expect(spec.verified_params).toBe(complete ? 16 + elements : 16)
    expect(spec.verification?.status).toBe(complete ? 'verified' : 'partial')
    expect(spec.param_source).toBe(complete ? 'safetensors' : 'partial')
  })

  it('checks the component prefix and shard on initial and lazy probes', async () => {
    const q = 'model.layers.0.self_attn.q_proj.weight'
    const k = 'model.layers.1.self_attn.k_proj.weight'
    const weight_map = { [q]: 'a.safetensors', [k]: 'b.safetensors' }
    const meta = { dtype: 'F32', shape: [4, 4] }
    const fetchFn: typeof fetch = async (input, init) => {
      const url = String(input)
      if (url.endsWith('/model_index.json')) return Response.json({ transformer: ['diffusers', 'Transformer'] })
      if (url.endsWith('/transformer/model.safetensors.index.json')) return Response.json({ weight_map })
      if (url.endsWith('/transformer/a.safetensors') || url.endsWith('/transformer/b.safetensors')) {
        const bytes = makeStHeaderBytes(url.endsWith('/a.safetensors')
          ? { [q]: meta, [k]: { ...meta, shape: [99] } }
          : { [k]: meta })
        const range = (init?.headers as Record<string, string>)?.Range
        return new Response(range === 'bytes=0-7' ? bytes.slice(0, 8) : bytes.slice(8), { status: 206 })
      }
      return new Response(null, { status: 404 })
    }
    const initial = await loadModelEvidence('test/component-shards', { fetchFn })
    expect(initial.tensorMeta).toEqual({ [`transformer.${q}`]: meta })
    const next = await probeLayerShardIntoEvidence(initial, 1, { fetchFn })
    expect(next.tensorMeta[`transformer.${k}`]).toEqual(meta)
    expect(next.inventory.coverage.confidence).toBe('verified')
  })

  it('does not use a later shard to fill a missing key from a different header', async () => {
    const q = 'model.layers.0.self_attn.q_proj.weight'
    const k = 'model.layers.1.self_attn.k_proj.weight'
    const evidence = createEvidenceFromFixtures({
      repoId: 'test/lazy',
      weightMap: { [q]: 'first.safetensors', [k]: 'second.safetensors' },
      probedShards: ['first.safetensors'],
    })
    const meta = { dtype: 'F32', shape: [4, 4] }
    const bytes = makeStHeaderBytes({ [q]: meta, [k]: meta })
    const next = await probeLayerShardIntoEvidence(evidence, 1, {
      fetchFn: async (_, init) => {
        const range = (init?.headers as Record<string, string>)?.Range
        return new Response(range === 'bytes=0-7' ? bytes.slice(0, 8) : bytes.slice(8), { status: 206 })
      },
    })
    expect(next.inventory.coverage).toMatchObject({
      shardsInspected: 2, tensorsWithVerifiedShapes: 1, confidence: 'partial',
    })
    expect(next.inventory.note).toContain(q)
    expect(next.tensorMeta[k]).toEqual(meta)
    expect(next.tensorMeta[q]).toBeUndefined()
  })

  it('fuses config.json + SafeTensors once without duplicate inventory shard fetches and binds 100% of atlas flows', async () => {
    const dsWeightMap: Record<string, string> = {
      'model.embed_tokens.weight': 'model-00001.safetensors',
      'model.norm.weight': 'model-00003.safetensors',
      'lm_head.weight': 'model-00003.safetensors',
    }
    for (let i = 0; i < 3; i++) {
      dsWeightMap[`model.layers.${i}.self_attn.kv_a_proj_with_mqa.weight`] = 'model-00001.safetensors'
      dsWeightMap[`model.layers.${i}.mlp.gate_proj.weight`] = 'model-00001.safetensors'
    }
    for (let i = 3; i < 6; i++) {
      dsWeightMap[`model.layers.${i}.self_attn.kv_a_proj_with_mqa.weight`] = 'model-00002.safetensors'
      dsWeightMap[`model.layers.${i}.mlp.experts.0.gate_proj.weight`] = 'model-00002.safetensors'
      dsWeightMap[`model.layers.${i}.mlp.experts.255.gate_proj.weight`] = 'model-00002.safetensors'
      dsWeightMap[`model.layers.${i}.mlp.shared_experts.gate_proj.weight`] = 'model-00002.safetensors'
    }
    const stBytes = makeStHeaderBytes({
      'model.embed_tokens.weight': { dtype: 'F8_E4M3', shape: [129280, 7168] },
      'model.layers.0.mlp.gate_proj.weight': { dtype: 'F8_E4M3', shape: [18432, 7168] },
      'model.layers.3.mlp.experts.0.gate_proj.weight': { dtype: 'F8_E4M3', shape: [2048, 7168] },
      'lm_head.weight': { dtype: 'BF16', shape: [129280, 7168] },
    })
    const dsConfig = {
      model_type: 'deepseek_v3',
      architectures: ['DeepseekV3ForCausalLM'],
      hidden_size: 7168,
      num_hidden_layers: 6,
      num_attention_heads: 128,
      num_key_value_heads: 128,
      intermediate_size: 18432,
      moe_intermediate_size: 2048,
      vocab_size: 129280,
      max_position_embeddings: 163840,
      rope_theta: 10000,
      n_routed_experts: 256,
      n_shared_experts: 1,
      num_experts_per_tok: 8,
      first_k_dense_replace: 3,
      q_lora_rank: 1536,
      kv_lora_rank: 512,
      qk_nope_head_dim: 128,
      qk_rope_head_dim: 64,
      v_head_dim: 128,
    }

    let fetchCount = 0
    const origFetch = globalThis.fetch
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      fetchCount++
      const url = String(input)
      if (url.endsWith('/config.json')) {
        return new Response(JSON.stringify(dsConfig), { status: 200 })
      }
      if (url.endsWith('/model.safetensors.index.json')) {
        return new Response(JSON.stringify({ weight_map: dsWeightMap }), { status: 200 })
      }
      if (url.endsWith('.safetensors')) {
        const range = (init?.headers as Record<string, string>)?.Range ?? ''
        const m = /^bytes=(\d+)-(\d+)$/.exec(range)
        const slice = m ? stBytes.slice(Number(m[1]), Number(m[2]) + 1) : stBytes
        return new Response(slice, { status: 206 })
      }
      return new Response('Not Found', { status: 404 })
    }) as typeof fetch

    try {
      const scene = await fetchCompiledScene('deepseek-ai/DeepSeek-V3')
      const fetchesAfterScene = fetchCount
      const inv = await fetchModelInventory('deepseek-ai/DeepSeek-V3')
      expect(fetchCount).toBe(fetchesAfterScene)
      expect(inv.available).toBe(true)

      // Config scalars preserved accurately (no hardcoded 32k/1M overwrite)
      expect(scene.archSpec.context_length).toBe(163840)
      expect(scene.archSpec.rope_theta).toBe(10000)
      expect(scene.archSpec.moe?.experts_per_tok).toBe(8)
      expect(scene.archSpec.moe?.num_experts).toBe(256)
      expect(scene.archSpec.moe?.dense_layers).toBe(3)
      expect(scene.archSpec.attention.mla?.kv_lora_rank).toBe(512)

      // 100% 3D atlas flow binding
      const atlas = scene.buildAtlas({
        tokens: [{ text: 'Hello', tokenId: 1 }],
        grid: null,
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      const timeline = scene.buildFlowTimeline({
        prompt: 'Hello',
        preset: 3,
        selectedLayer: 0,
        selectedVisionLayer: 0,
      })
      expect(timeline.length).toBeGreaterThan(10)
      for (const stage of timeline) {
        expect(atlas.flows.has(stage.id), `missing 3D flow for stage '${stage.id}'`).toBe(true)
      }

      // Layer switch + 4-mode export use exact same CompiledModelScene
      const exports4 = scene.exportAll4Modes({ selectedLayer: 3 })
      expect(exports4.preset2.svg).toContain('<svg')
      expect(exports4.preset3.svg).toContain('<svg')
      const apiSvg = await generateDiagramSvg('deepseek-ai/DeepSeek-V3', 'preset2')
      expect(apiSvg).toContain('<svg')
    } finally {
      globalThis.fetch = origFetch
    }
  })

  it('merges multi-component Diffusers repos with subcomponent configs into verified evidence', async () => {
    const fluxTfBytes = makeStHeaderBytes({
      'transformer_blocks.0.attn.to_q.weight': { dtype: 'BF16', shape: [3072, 3072] },
    })
    const fluxVaeBytes = makeStHeaderBytes({
      'decoder.conv_out.weight': { dtype: 'BF16', shape: [3, 128, 3, 3] },
    })
    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input)
      if (url.endsWith('/model_index.json')) {
        return new Response(
          JSON.stringify({ _class_name: 'FluxPipeline', transformer: ['diffusers', 'FluxTransformer2DModel'], vae: ['diffusers', 'AutoencoderKL'] }),
          { status: 200 }
        )
      }
      if (url.endsWith('/transformer/config.json')) {
        return new Response(JSON.stringify({ _class_name: 'FluxTransformer2DModel', num_layers: 19, num_single_layers: 38 }), { status: 200 })
      }
      if (url.endsWith('/transformer/diffusion_pytorch_model.safetensors')) {
        const m = /^bytes=(\d+)-(\d+)$/.exec((init?.headers as Record<string, string>)?.Range ?? '')
        return new Response(m ? fluxTfBytes.slice(Number(m[1]), Number(m[2]) + 1) : fluxTfBytes, { status: 206 })
      }
      if (url.endsWith('/vae/diffusion_pytorch_model.safetensors')) {
        const m = /^bytes=(\d+)-(\d+)$/.exec((init?.headers as Record<string, string>)?.Range ?? '')
        return new Response(m ? fluxVaeBytes.slice(Number(m[1]), Number(m[2]) + 1) : fluxVaeBytes, { status: 206 })
      }
      return new Response('Not Found', { status: 404 })
    }

    const ev = await loadModelEvidence('black-forest-labs/FLUX.1-dev', { fetchFn: mockFetch })
    expect(ev.safeTensorsSource).toBe('multi_component_index')
    expect(ev.subConfigs.transformer?._class_name).toBe('FluxTransformer2DModel')
    const scene = compileModelScene(ev)
    expect(scene.archSpec.subfamilyGraph).toBeTruthy()
    expect(scene.archSpec.subfamilyGraph?.nodes.some(n => n.column === 'left')).toBe(true)
    expect(scene.archSpec.subfamilyGraph?.nodes.some(n => n.column === 'right')).toBe(true)
  })
})
