import { beforeEach, describe, expect, it } from 'vitest'
import { clearEvidenceCache, loadModelEvidence } from '../evidence/loader'

const KEY = 'model.embed_tokens.weight'
const CHUNK = 64 * 1024
const CHECKPOINT_BYTES = 64 * 1024 * 1024
const config = { model_type: 'llama', hidden_size: 4, num_hidden_layers: 1, num_attention_heads: 1, vocab_size: 4 }

/** A valid SafeTensors prefix: 8-byte length + JSON header. */
function safetensorsPrefix(): Uint8Array {
  const header = new TextEncoder().encode(JSON.stringify({ [KEY]: { dtype: 'F32', shape: [4, 4], data_offsets: [0, 64] } }))
  const out = new Uint8Array(8 + header.byteLength)
  new DataView(out.buffer).setBigUint64(0, BigInt(header.byteLength), true)
  out.set(header, 8)
  return out
}

/** A streamed body that counts what is pulled from it, so nothing large is ever allocated. */
function countedBody(prefix: Uint8Array, totalBytes: number) {
  const stats = { sent: 0, cancelled: false }
  const stream = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        const chunk = stats.sent === 0 ? prefix : new Uint8Array(CHUNK)
        controller.enqueue(chunk)
        stats.sent += chunk.byteLength
        if (stats.sent >= totalBytes) controller.close()
      },
      cancel() {
        stats.cancelled = true
      },
    },
    { highWaterMark: 0 }
  )
  return { stream, stats }
}

/** `Response.url` is empty when built by hand; a browser reports the Hugging Face URL here. */
function fromHuggingFace(res: Response): Response {
  Object.defineProperty(res, 'url', { value: 'https://huggingface.co/test/repo/resolve/main/model.safetensors' })
  return res
}

/** Serves `config.json` and answers every `model.safetensors` request with `respond(range)`. */
function repoFetch(respond: (range: string) => Response, ranges: string[] = []): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith('/config.json')) return Response.json(config)
    if (url.endsWith('/model.safetensors')) {
      const range = (init?.headers as Record<string, string>)?.Range ?? ''
      ranges.push(range)
      return respond(range)
    }
    return new Response(null, { status: 404 })
  }) as typeof fetch
}

describe('bounded SafeTensors header reads', () => {
  beforeEach(() => clearEvidenceCache())

  it('cancels an ignored Range without consuming the checkpoint', async () => {
    const { stream, stats } = countedBody(safetensorsPrefix(), CHECKPOINT_BYTES)
    const ranges: string[] = []
    const fetchFn = repoFetch(
      () => new Response(stream, { status: 200, headers: { 'Content-Length': String(CHECKPOINT_BYTES) } }),
      ranges
    )
    const evidence = await loadModelEvidence('test/ignored-range', { fetchFn })
    expect(ranges).toEqual(['bytes=0-7'])
    expect(stats).toEqual({ sent: 0, cancelled: true })
    expect(evidence.tensorMeta[KEY]).toBeUndefined()
  })

  it('stops reading a header response that runs past the requested range', async () => {
    const prefix = safetensorsPrefix()
    const { stream, stats } = countedBody(prefix.slice(8), CHECKPOINT_BYTES)
    const fetchFn = repoFetch(range =>
      range === 'bytes=0-7' ? new Response(prefix.slice(0, 8), { status: 206 }) : new Response(stream, { status: 206 })
    )
    const evidence = await loadModelEvidence('test/overlong-header', { fetchFn })
    expect(evidence.tensorMeta[KEY].shape).toEqual([4, 4])
    expect(stats.cancelled).toBe(true)
    expect(stats.sent).toBeLessThanOrEqual(prefix.byteLength + CHUNK)
  })

  it('caps a Hugging Face probe response whose length is unknown', async () => {
    const { stream, stats } = countedBody(safetensorsPrefix(), CHECKPOINT_BYTES)
    const fetchFn = repoFetch(range =>
      range === 'bytes=0-7' ? fromHuggingFace(new Response(stream, { status: 200 })) : new Response(null, { status: 500 })
    )
    const evidence = await loadModelEvidence('test/unknown-length', { fetchFn })
    expect(evidence.tensorMeta[KEY].shape).toEqual([4, 4])
    expect(stats.cancelled).toBe(true)
    expect(stats.sent).toBeLessThanOrEqual(safetensorsPrefix().byteLength + CHUNK)
  })

  it('caps a Hugging Face header response whose length is unknown', async () => {
    const prefix = safetensorsPrefix()
    const { stream, stats } = countedBody(prefix, CHECKPOINT_BYTES)
    const fetchFn = repoFetch(range =>
      range === 'bytes=0-7'
        ? new Response(prefix.slice(0, 8), { status: 206 })
        : fromHuggingFace(new Response(stream, { status: 200 }))
    )
    const evidence = await loadModelEvidence('test/unknown-length-header', { fetchFn })
    expect(evidence.tensorMeta[KEY].shape).toEqual([4, 4])
    expect(stats.cancelled).toBe(true)
    expect(stats.sent).toBeLessThanOrEqual(prefix.byteLength + CHUNK)
  })

  it('cancels the body of an error response', async () => {
    const { stream, stats } = countedBody(new Uint8Array(CHUNK), CHECKPOINT_BYTES)
    const fetchFn = repoFetch(() => new Response(stream, { status: 500 }))
    await loadModelEvidence('test/error-body', { fetchFn })
    expect(stats).toEqual({ sent: 0, cancelled: true })
  })

  it('still reads a small file that a server returns whole', async () => {
    const prefix = safetensorsPrefix()
    const file = new Uint8Array(prefix.byteLength + 64)
    file.set(prefix)
    const ranges: string[] = []
    const fetchFn = repoFetch(
      () => new Response(file, { status: 200, headers: { 'Content-Length': String(file.byteLength) } }),
      ranges
    )
    const evidence = await loadModelEvidence('test/small-file', { fetchFn })
    expect(ranges).toEqual(['bytes=0-7'])
    expect(evidence.tensorMeta[KEY].shape).toEqual([4, 4])
  })
})
