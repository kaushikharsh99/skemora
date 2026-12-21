import { describe, expect, it } from 'vitest'
import { loadModelEvidence, probeLayerShardIntoEvidence } from '../evidence/loader'

const config = { model_type: 'llama', hidden_size: 4, num_attention_heads: 1, num_hidden_layers: 1 }
const embedding = 'model.embed_tokens.weight'
const k = 'model.layers.0.self_attn.k_proj.weight'

function recordingFetch(urls: string[]): typeof fetch {
  return async (input, init) => {
    const url = String(input)
    urls.push(url)
    if (url.endsWith('/config.json')) return Response.json(config)
    if (url.endsWith('/model.safetensors.index.json')) {
      return Response.json({ weight_map: { [embedding]: 'a', [k]: 'b' } })
    }
    if (url.endsWith('/a') || url.endsWith('/b')) {
      const name = url.endsWith('/a') ? embedding : k
      const header = JSON.stringify({ [name]: { dtype: 'F32', shape: [4, 4], data_offsets: [0, 64] } })
      const length = new ArrayBuffer(8)
      new DataView(length).setBigUint64(0, BigInt(header.length), true)
      const range = (init?.headers as Record<string, string>)?.Range
      return new Response(range === 'bytes=0-7' ? new Uint8Array(length) : header, { status: 206 })
    }
    return new Response(null, { status: 404 })
  }
}

describe('checkpoint revisions', () => {
  it.each([undefined, 'v2'])('keeps the same revision during lazy reads (%s)', async revision => {
    const urls: string[] = []
    const fetchFn = recordingFetch(urls)
    const initial = await loadModelEvidence('test/revision', { revision, fetchFn, maxProbeShards: 1 })
    const next = await probeLayerShardIntoEvidence(initial, 0, { fetchFn })
    const expected = revision ?? 'main'
    expect(initial.probedShards).toEqual(['a'])
    expect(next.probedShards).toEqual(['a', 'b'])
    expect(next.tensorMeta[k].shape).toEqual([4, 4])
    expect(urls.some(url => url.endsWith(`/resolve/${expected}/b`))).toBe(true)
    expect(urls.every(url => url.includes(`/${expected}/`))).toBe(true)
    expect(initial.revision).toBe(expected)
    expect(initial.inventory.coverage?.modelRevision).toBe(expected)
    expect(next.inventory.coverage?.modelRevision).toBe(expected)
  })

  it('does not mix a different revision into pinned evidence', async () => {
    const urls: string[] = []
    const fetchFn = recordingFetch(urls)
    const initial = await loadModelEvidence('test/conflict', { revision: 'v2', fetchFn, maxProbeShards: 1 })
    urls.length = 0
    const next = await probeLayerShardIntoEvidence(initial, 0, { revision: 'main', fetchFn })
    expect(urls).toEqual([])
    expect(next).toBe(initial)
  })

  it('looks up nested configs using the pinned revision’s file list', async () => {
    const urls: string[] = []
    const evidence = await loadModelEvidence('test/nested', {
      revision: 'v2',
      fetchFn: async input => {
        const url = String(input)
        urls.push(url)
        if (url.endsWith('/api/models/test/nested/revision/v2')) {
          return Response.json({ siblings: [{ rfilename: 'transformer/config.json' }] })
        }
        if (url.endsWith('/raw/v2/transformer/config.json')) return Response.json(config)
        return new Response(null, { status: 404 })
      },
    })
    expect(evidence.rawConfig).toEqual(config)
    expect(evidence.inventory.coverage?.modelRevision).toBe('v2')
    expect(urls).not.toContain('https://huggingface.co/api/models/test/nested')
  })
})
