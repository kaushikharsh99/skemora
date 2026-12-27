import { beforeEach, describe, expect, it } from 'vitest'
import { computeShapeAlgebra, parseBlockSchedule } from '../evidence/topology'
import { clearEvidenceCache, loadModelEvidence, probeLayerShardIntoEvidence } from '../evidence/loader'

describe('issue #162: shape algebra, block schedule, and lazy shard probe integrity', () => {
  beforeEach(() => clearEvidenceCache())

  it('infers exact hiddenSize & moeIntermediateSize for 3D stacked down_proj and fused gate_up_proj', () => {
    const metaDown = {
      'model.layers.0.mlp.experts.down_proj': { shape: [32, 2048, 768], dtype: 'BF16' },
      'model.layers.0.mlp.experts.gate_up_proj': { shape: [32, 1536, 2048], dtype: 'BF16' },
    }
    const wm = Object.fromEntries(Object.keys(metaDown).map(k => [k, 'model.safetensors']))
    const sch = parseBlockSchedule(wm, metaDown, 'single_header')
    const alg = computeShapeAlgebra({ rawConfig: null, subConfigs: {}, schedule: sch, tensorMeta: metaDown })
    expect(alg.hiddenSize).toBe(2048)
    expect(alg.moeIntermediateSize).toBe(768)
    expect(alg.routedExperts).toBe(32)
    expect(alg.intermediateSize).toBeUndefined()
  })

  it('ignores linear_attn.norm.weight when config specifies hidden_size', () => {
    const meta = {
      'model.layers.0.linear_attn.norm.weight': { shape: [128], dtype: 'BF16' },
      'model.layers.0.mlp.down_proj.weight': { shape: [2048, 5632], dtype: 'BF16' },
    }
    const sch = parseBlockSchedule(Object.fromEntries(Object.keys(meta).map(k => [k, 's1.safetensors'])), meta, 'single_header')
    const alg = computeShapeAlgebra({ rawConfig: { hidden_size: 2048 }, subConfigs: {}, schedule: sch, tensorMeta: meta })
    expect(alg.hiddenSize).toBe(2048)
  })

  it('solves fused QKV geometry when q_dim !== hidden_size or outRows > 3*H', () => {
    // Qwen3-style: H=1024, heads=16, kv=8, head_dim=128 -> q=2048, kv=1024, outRows=4096 (> 3*H)
    const meta = {
      'model.embed_tokens.weight': { shape: [151936, 1024], dtype: 'BF16' },
      'model.layers.0.self_attn.qkv_proj.weight': { shape: [4096, 1024], dtype: 'BF16' },
    }
    const cfg = { hidden_size: 1024, num_attention_heads: 16, head_dim: 128 }
    const sch = parseBlockSchedule(Object.fromEntries(Object.keys(meta).map(k => [k, 'm.safetensors'])), meta, 'single_header')
    const alg = computeShapeAlgebra({ rawConfig: cfg, subConfigs: {}, schedule: sch, tensorMeta: meta })
    expect(alg.numAttentionHeads).toBe(16)
    expect(alg.numKvHeads).toBe(8)
    expect(alg.inferredAttentionKind).toBe('GQA')
  })

  it('does not misclassify rank >= 64 LoRA adapters as MLA', () => {
    const meta = {
      'model.layers.0.attn.c_attn.lora_A.weight': { shape: [128, 1024], dtype: 'F16' },
      'model.layers.0.attn.c_attn.lora_B.weight': { shape: [1024, 128], dtype: 'F16' },
    }
    const sch = parseBlockSchedule(Object.fromEntries(Object.keys(meta).map(k => [k, 'a.safetensors'])), meta, 'single_header')
    const alg = computeShapeAlgebra({ rawConfig: { hidden_size: 1024 }, subConfigs: {}, schedule: sch, tensorMeta: meta })
    expect(alg.inferredMla).toBe(false)
    expect(alg.inferredAttentionKind).not.toBe('MLA')
  })

  it('separates multi-tower schedules by prefix and disables cycle inference across gaps or mixed towers', () => {
    const wm = {
      'encoder.layers.0.self_attn.q_proj.weight': 's1',
      'encoder.layers.2.self_attn.q_proj.weight': 's1',
      'decoder.layers.0.self_attn.q_proj.weight': 's1',
      'decoder.layers.0.cross_attn.q_proj.weight': 's1',
    }
    const sch = parseBlockSchedule(wm, {}, 'index_json')
    expect(sch.pattern).toBe('multi_component')
    expect(sch.cyclePeriod).toBeUndefined()
    expect(sch.variants.length).toBeGreaterThanOrEqual(2)
  })

  it('retains root model.safetensors when Sentence-Transformers modules.json declares path ""', async () => {
    const stBytes = (header: Record<string, any>) => {
      const json = new TextEncoder().encode(JSON.stringify(header))
      const out = new Uint8Array(8 + json.byteLength)
      new DataView(out.buffer).setBigUint64(0, BigInt(json.byteLength), true)
      out.set(json, 8)
      return out
    }
    const rootHdr = stBytes({ 'encoder.layer.0.attention.self.query.weight': { dtype: 'F32', shape: [384, 384], data_offsets: [0, 589824] } })
    const denseHdr = stBytes({ linear: { dtype: 'F32', shape: [384, 384], data_offsets: [0, 589824] } })
    const fetchFn = (async (input: RequestInfo | URL) => {
      const u = String(input)
      if (u.endsWith('/config.json') && !u.includes('2_Dense')) return Response.json({ model_type: 'bert', hidden_size: 384, num_hidden_layers: 1 })
      if (u.endsWith('/modules.json')) return Response.json([{ idx: 0, path: '', type: 'sentence_transformers.models.Transformer' }, { idx: 1, path: '2_Dense', type: 'sentence_transformers.models.Dense' }])
      if (u.endsWith('/2_Dense/model.safetensors')) return new Response(denseHdr, { status: 206 })
      if (u.endsWith('/model.safetensors')) return new Response(rootHdr, { status: 206 })
      return new Response(null, { status: 404 })
    }) as typeof fetch
    const ev = await loadModelEvidence('test/st-root-plus-dense', { fetchFn })
    expect(ev.weightMap['encoder.layer.0.attention.self.query.weight']).toBe('model.safetensors')
    expect(ev.weightMap['2_Dense.linear']).toBe('2_Dense/model.safetensors')
  })

  it('rethrows failed/aborted lazy shard probes instead of returning stale evidence silently', async () => {
    const wm = { 'model.layers.5.self_attn.q_proj.weight': 'shard-5.safetensors' }
    const ev = {
      repoId: 'test/fail-probe',
      revision: 'main',
      rawConfig: null,
      subConfigs: {},
      modelIndex: null,
      modulesJson: null,
      adapterConfig: null,
      repoMeta: null,
      safeTensorsSource: 'index_json' as const,
      weightMap: wm,
      tensorMeta: {},
      probedShards: [],
      inventory: {
        tensors: [],
        available: true,
        coverage: {
          totalNamedTensors: 1,
          tensorsWithVerifiedShapes: 0,
          tensorsWithoutShapeMetadata: 1,
          shardsInspected: 0,
          shardsNotInspected: 1,
          confidence: 'config' as const,
          modelRevision: 'main',
        },
      },
      schedule: parseBlockSchedule(wm, {}, 'index_json'),
      algebra: computeShapeAlgebra({ rawConfig: null, subConfigs: {}, schedule: parseBlockSchedule(wm, {}, 'index_json'), tensorMeta: {} }),
    }
    const abortErr = new DOMException('Aborted', 'AbortError')
    await expect(
      probeLayerShardIntoEvidence(ev, 5, { fetchFn: (async () => { throw abortErr }) as typeof fetch })
    ).rejects.toThrow(/Aborted/)
    await expect(
      probeLayerShardIntoEvidence(ev, 5, { fetchFn: (async () => { throw new Error('network down') }) as typeof fetch })
    ).rejects.toThrow(/network down/)
  })
})
