import { beforeEach, describe, expect, it } from 'vitest'
import { clearTokenizerCache, fetchHfTokenizer, parseHfTokenizer } from '../index'
import { simulateDecodeTimeline } from '../../inference/decodeSim'
import { parseConfig } from '../../spec'

describe('HF tokenizer.json engine & decode KV-cache simulator (#195)', () => {
  beforeEach(() => clearTokenizerCache())

  it('encodes exact token IDs for BPE with merges, ByteLevel, and special tokens', () => {
    const bpeJson = {
      model: {
        type: 'BPE',
        unk_token: '<unk>',
        vocab: { '<unk>': 0, h: 1, e: 2, l: 3, o: 4, he: 5, ll: 6, hell: 7, hello: 8, 'Ġ': 9 },
        merges: ['h e', 'l l', 'he ll', 'hell o'],
      },
      pre_tokenizer: { type: 'ByteLevel' },
      added_tokens: [{ id: 100, content: '<|im_start|>', special: true }],
    }
    const tok = parseHfTokenizer('test/bpe', bpeJson, {
      chat_template: '{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}',
    })
    const res = tok.encode('<|im_start|>hello')
    expect(res.source).toBe('hf_tokenizer_json')
    expect(res.modelType).toBe('bpe')
    expect(res.tokens.map(t => t.id)).toEqual([100, 8])
    expect(res.tokens[0].special).toBe(true)
    expect(res.fertilityWords).toBe(2)

    const chat = tok.formatChat([{ role: 'user', content: 'hello' }])
    expect(chat.rendered).toContain('<|im_start|>user\nhello<|im_end|>')
  })

  it('encodes exact token IDs for WordPiece with ## continuations and [UNK]', () => {
    const wpJson = {
      model: {
        type: 'WordPiece',
        unk_token: '[UNK]',
        continuing_subword_prefix: '##',
        vocab: { '[UNK]': 0, play: 1, '##ing': 2, '!': 3 },
      },
      normalizer: { lowercase: true },
    }
    const tok = parseHfTokenizer('test/wp', wpJson)
    const res = tok.encode('Playing! zzz')
    expect(res.modelType).toBe('wordpiece')
    expect(res.tokens.map(t => t.id)).toEqual([1, 2, 3, 0])
  })

  it('encodes exact token IDs for Unigram/SentencePiece via Viterbi DP', () => {
    const uniJson = {
      model: {
        type: 'Unigram',
        unk_id: 0,
        vocab: [
          ['<unk>', -100],
          ['▁', -2],
          ['▁hi', -0.5],
          ['h', -3],
          ['i', -3],
          ['!', -1],
        ],
      },
    }
    const tok = parseHfTokenizer('test/uni', uniJson)
    const res = tok.encode('hi!')
    expect(res.modelType).toBe('unigram')
    expect(res.tokens.map(t => t.id)).toEqual([2, 5])
  })

  it('returns null gracefully when remote tokenizer.json is 404 or 401', async () => {
    const mockFetch = (async () => new Response(null, { status: 404 })) as typeof fetch
    const hit = await fetchHfTokenizer('org/gated', { fetchFn: mockFetch })
    expect(hit).toBeNull()
  })

  it('simulates linear KV growth, sliding-window cap, MLA latent compression, and O(1) SSM state', () => {
    const gqa = parseConfig({
      model_type: 'llama',
      architectures: ['LlamaForCausalLM'],
      hidden_size: 256,
      intermediate_size: 512,
      num_hidden_layers: 4,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      vocab_size: 1024,
      rope_theta: 10000,
    }, 'test/gqa')
    const gqaSim = simulateDecodeTimeline(gqa, { promptTokens: 10, decodeSteps: 6, speculative: true })
    expect(gqaSim.mode).toBe('standard_kv')
    expect(gqaSim.steps[0].phase).toBe('prefill')
    expect(gqaSim.steps[6].kvCacheBytes).toBeGreaterThan(gqaSim.steps[0].kvCacheBytes)
    expect(gqaSim.steps[6].ropeAnglesRad).not.toBeNull()
    expect(gqaSim.hasIllustrativeDraft).toBe(true)

    const sw = parseConfig({
      model_type: 'mistral',
      architectures: ['MistralForCausalLM'],
      hidden_size: 256,
      intermediate_size: 512,
      num_hidden_layers: 4,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      sliding_window: 12,
      vocab_size: 1024,
    }, 'test/sw')
    const swSim = simulateDecodeTimeline(sw, { promptTokens: 10, decodeSteps: 6 })
    expect(swSim.mode).toBe('sliding_window')
    expect(swSim.steps[6].cachedTokens).toBe(12)
    expect(swSim.steps[6].evictedTokens).toBe(4)

    const mla = parseConfig({
      model_type: 'deepseek_v3',
      architectures: ['DeepseekV3ForCausalLM'],
      hidden_size: 256,
      intermediate_size: 512,
      num_hidden_layers: 4,
      num_attention_heads: 8,
      kv_lora_rank: 64,
      qk_nope_head_dim: 32,
      qk_rope_head_dim: 32,
      v_head_dim: 32,
      vocab_size: 1024,
    }, 'test/mla')
    const mlaSim = simulateDecodeTimeline(mla, { promptTokens: 10, decodeSteps: 6 })
    expect(mlaSim.mode).toBe('mla_latent')
    expect(mlaSim.kvPerTokenBytes).toBeLessThan(gqaSim.kvPerTokenBytes * 2)

    const ssmSpec = {
      ...gqa,
      delta: { keyHeads: 4, valueHeads: 4, keyDim: 32, valueDim: 32, kernel: 4, streams: null, indexBudget: null, tables: [] },
      layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'linear_attention'],
      kv_cache_per_token_bytes: 0,
    }
    const ssmSim = simulateDecodeTimeline(ssmSpec, { promptTokens: 10, decodeSteps: 6 })
    expect(ssmSim.mode).toBe('pure_ssm')
    expect(ssmSim.steps[0].ssmStateBytes).toBe(ssmSim.steps[6].ssmStateBytes)
    expect(ssmSim.steps[6].kvCacheBytes).toBe(0)
  })
})
