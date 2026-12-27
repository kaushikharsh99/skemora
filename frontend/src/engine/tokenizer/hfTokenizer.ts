/**
 * Pure-TypeScript Hugging Face `tokenizer.json` + `tokenizer_config.json` parser & encoder.
 * Supports BPE (with GPT-2 ByteLevel mapping & merges), WordPiece (`##` greedy longest-match),
 * and Unigram/SentencePiece (Viterbi max-log-prob DP with metaspace `▁`).
 * Zero WASM, zero server round-trips. Falls back explicitly to `null` when unavailable.
 */
import { encodeHfRevision, isSafeHfRepoId } from '../../formats/common/hfUrl'
import type { ChatMessage, EncodedToken, LoadedHfTokenizer, TokenizeResult } from './types'

const TOKENIZER_CACHE = new Map<string, Promise<LoadedHfTokenizer | null>>()
const UTF8_ENC = new TextEncoder()

export function clearTokenizerCache(): void {
  TOKENIZER_CACHE.clear()
}

/** Build GPT-2 / Llama-3 / Qwen ByteLevel byte->unicode mapping (reversible 256-entry table). */
function buildBytesToUnicode(): Map<number, string> {
  const bs: number[] = []
  for (let b = 33; b <= 126; b++) bs.push(b)
  for (let b = 161; b <= 172; b++) bs.push(b)
  for (let b = 174; b <= 255; b++) bs.push(b)
  const cs = [...bs]
  let n = 0
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b)
      cs.push(256 + n)
      n++
    }
  }
  const map = new Map<number, string>()
  for (let i = 0; i < bs.length; i++) {
    map.set(bs[i], String.fromCharCode(cs[i]))
  }
  return map
}

const BYTE_TO_UNICODE = buildBytesToUnicode()

function toByteLevelString(text: string): string {
  const raw = UTF8_ENC.encode(text)
  let out = ''
  for (let i = 0; i < raw.byteLength; i++) {
    out += BYTE_TO_UNICODE.get(raw[i]) ?? ''
  }
  return out
}

function computeFertility(text: string, tokenCount: number): { words: number; chars: number } {
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0
  const charCount = text.length
  return {
    words: wordCount > 0 ? Number((tokenCount / wordCount).toFixed(3)) : 0,
    chars: charCount > 0 ? Number((tokenCount / charCount).toFixed(3)) : 0,
  }
}

function splitAddedTokens(
  text: string,
  addedSorted: Array<{ content: string; id: number; special: boolean }>
): Array<{ text: string; added?: { id: number; special: boolean } }> {
  if (addedSorted.length === 0 || !text) return [{ text }]
  const segments: Array<{ text: string; added?: { id: number; special: boolean } }> = []
  let pos = 0
  while (pos < text.length) {
    let bestIdx = -1
    let bestTok: { content: string; id: number; special: boolean } | null = null
    for (const tok of addedSorted) {
      const idx = text.indexOf(tok.content, pos)
      if (idx === -1) continue
      if (bestIdx === -1 || idx < bestIdx || (idx === bestIdx && tok.content.length > bestTok!.content.length)) {
        bestIdx = idx
        bestTok = tok
      }
    }
    if (!bestTok || bestIdx < 0) {
      segments.push({ text: text.slice(pos) })
      break
    }
    if (bestIdx > pos) {
      segments.push({ text: text.slice(pos, bestIdx) })
    }
    segments.push({ text: bestTok.content, added: { id: bestTok.id, special: bestTok.special } })
    pos = bestIdx + bestTok.content.length
  }
  return segments
}

function bpeMergeSymbols(symbols: string[], mergeRanks: Map<string, number>): string[] {
  let word = symbols.slice()
  while (word.length > 1) {
    let bestRank = Infinity
    let bestPos = -1
    for (let i = 0; i < word.length - 1; i++) {
      const rank = mergeRanks.get(`${word[i]}\u0000${word[i + 1]}`)
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank
        bestPos = i
      }
    }
    if (bestPos < 0) break
    const merged = word[bestPos] + word[bestPos + 1]
    word = [...word.slice(0, bestPos), merged, ...word.slice(bestPos + 2)]
  }
  return word
}

function tokenStringFromAdded(v: unknown): string | null {
  if (typeof v === 'string') return v
  if (v && typeof v === 'object' && typeof (v as any).content === 'string') return (v as any).content
  return null
}

function renderSimpleChatTemplate(
  messages: ChatMessage[],
  template: string | null,
  bosToken: string | null,
  eosToken: string | null
): string {
  if (template && template.includes('<|im_start|>')) {
    return messages.map(m => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('') + '<|im_start|>assistant\n'
  }
  if (template && template.includes('<|start_header_id|>')) {
    const bos = bosToken ?? '<|begin_of_text|>'
    return (
      bos +
      messages.map(m => `<|start_header_id|>${m.role}<|end_header_id|>\n\n${m.content}<|eot_id|>`).join('') +
      '<|start_header_id|>assistant<|end_header_id|>\n\n'
    )
  }
  if (template && template.includes('[INST]')) {
    const bos = bosToken ?? '<s>'
    const eos = eosToken ?? '</s>'
    return messages
      .map(m => (m.role === 'user' ? `${bos}[INST] ${m.content} [/INST]` : ` ${m.content}${eos}`))
      .join('')
  }
  return messages.map(m => `${m.role}: ${m.content}`).join('\n') + '\nassistant:'
}

/**
 * Parse a Hugging Face `tokenizer.json` object (and optional `tokenizer_config.json`)
 * into a pure-TS encoder implementing BPE, WordPiece, or Unigram.
 */
export function parseHfTokenizer(
  repoId: string,
  tokenizerJson: Record<string, any>,
  tokenizerConfig?: Record<string, any> | null
): LoadedHfTokenizer {
  const model = tokenizerJson?.model ?? {}
  const rawType = String(model.type ?? '').toLowerCase()
  const modelType: Exclude<'bpe' | 'wordpiece' | 'unigram', 'never'> =
    rawType === 'wordpiece'
      ? 'wordpiece'
      : rawType === 'unigram'
        ? 'unigram'
        : 'bpe'

  const preType = String(tokenizerJson?.pre_tokenizer?.type ?? '').toLowerCase()
  const preTokensList = Array.isArray(tokenizerJson?.pre_tokenizer?.pretokenizers)
    ? tokenizerJson.pre_tokenizer.pretokenizers
    : []
  const usesByteLevel =
    preType === 'bytelevel' ||
    preTokensList.some((p: any) => String(p?.type ?? '').toLowerCase() === 'bytelevel') ||
    String(tokenizerJson?.decoder?.type ?? '').toLowerCase() === 'bytelevel'
  const usesMetaspace =
    modelType === 'unigram' ||
    preType === 'metaspace' ||
    preTokensList.some((p: any) => String(p?.type ?? '').toLowerCase() === 'metaspace')

  const addedTokensRaw = Array.isArray(tokenizerJson?.added_tokens) ? tokenizerJson.added_tokens : []
  const addedSorted = addedTokensRaw
    .filter((t: any) => t && typeof t.content === 'string' && typeof t.id === 'number')
    .map((t: any) => ({ content: String(t.content), id: Number(t.id), special: Boolean(t.special) }))
    .sort((a: { content: string }, b: { content: string }) => b.content.length - a.content.length)

  const vocabMap = new Map<string, number>()
  const unigramScores = new Map<string, number>()
  let unkToken: string | null =
    typeof model.unk_token === 'string'
      ? model.unk_token
      : tokenStringFromAdded(tokenizerConfig?.unk_token)
  let unkId: number | null = typeof model.unk_id === 'number' ? model.unk_id : null

  if (modelType === 'unigram' && Array.isArray(model.vocab)) {
    for (let i = 0; i < model.vocab.length; i++) {
      const entry = model.vocab[i]
      if (Array.isArray(entry) && typeof entry[0] === 'string') {
        vocabMap.set(entry[0], i)
        unigramScores.set(entry[0], typeof entry[1] === 'number' ? entry[1] : -10)
      }
    }
    if (unkId !== null && Array.isArray(model.vocab[unkId])) {
      unkToken = String(model.vocab[unkId][0])
    }
  } else if (model.vocab && typeof model.vocab === 'object') {
    for (const [tok, id] of Object.entries(model.vocab as Record<string, unknown>)) {
      if (typeof id === 'number') vocabMap.set(tok, id)
    }
  }
  for (const at of addedSorted) {
    if (!vocabMap.has(at.content)) vocabMap.set(at.content, at.id)
  }
  if (unkId === null && unkToken && vocabMap.has(unkToken)) {
    unkId = vocabMap.get(unkToken) ?? null
  }

  const mergeRanks = new Map<string, number>()
  if (modelType === 'bpe' && Array.isArray(model.merges)) {
    for (let i = 0; i < model.merges.length; i++) {
      const m = model.merges[i]
      if (typeof m === 'string') {
        const sp = m.indexOf(' ')
        if (sp > 0) mergeRanks.set(`${m.slice(0, sp)}\u0000${m.slice(sp + 1)}`, i)
      } else if (Array.isArray(m) && m.length >= 2) {
        mergeRanks.set(`${String(m[0])}\u0000${String(m[1])}`, i)
      }
    }
  }

  const continuingPrefix = typeof model.continuing_subword_prefix === 'string' ? model.continuing_subword_prefix : '##'
  const byteFallbackEnabled = Boolean(model.byte_fallback)
  const bosToken = tokenStringFromAdded(tokenizerConfig?.bos_token)
  const eosToken = tokenStringFromAdded(tokenizerConfig?.eos_token)
  const chatTemplate = typeof tokenizerConfig?.chat_template === 'string' ? tokenizerConfig.chat_template : null

  const encodeSegmentBpe = (seg: string, out: EncodedToken[], warnings: string[]) => {
    const chunks = usesByteLevel
      ? seg.match(/\s+[^\s]+|\s+|[^\s]+/g) ?? []
      : seg.match(/\S+|\s+/g) ?? []
    for (const chunk of chunks) {
      if (!usesByteLevel && /^\s+$/.test(chunk)) continue
      const prepared = usesByteLevel ? toByteLevelString(chunk) : chunk
      const symbols = Array.from(prepared)
      const merged = bpeMergeSymbols(symbols, mergeRanks)
      for (const piece of merged) {
        const id = vocabMap.get(piece)
        if (id !== undefined) {
          out.push({ index: out.length, id, text: piece })
        } else if (byteFallbackEnabled) {
          const bytes = UTF8_ENC.encode(piece)
          for (let bi = 0; bi < bytes.byteLength; bi++) {
            const hexTok = `<0x${bytes[bi].toString(16).toUpperCase().padStart(2, '0')}>`
            out.push({
              index: out.length,
              id: vocabMap.get(hexTok) ?? unkId ?? 0,
              text: hexTok,
              byteFallback: true,
            })
          }
        } else {
          if (unkId === null) warnings.push(`Unknown BPE token '${piece}' emitted with id=0`)
          out.push({ index: out.length, id: unkId ?? 0, text: unkToken ?? piece })
        }
      }
    }
  }

  const encodeSegmentWordPiece = (seg: string, out: EncodedToken[]) => {
    const lowerCase = Boolean(tokenizerJson?.normalizer?.lowercase)
    const raw = (lowerCase ? seg.toLowerCase() : seg).match(/[A-Za-z0-9]+|[^\sA-Za-z0-9]/g) ?? []
    for (const word of raw) {
      if (vocabMap.has(word)) {
        out.push({ index: out.length, id: vocabMap.get(word)!, text: word })
        continue
      }
      const subTokens: EncodedToken[] = []
      let start = 0
      let failed = false
      while (start < word.length) {
        let end = word.length
        let matched: string | null = null
        while (start < end) {
          const cand = (start > 0 ? continuingPrefix : '') + word.slice(start, end)
          if (vocabMap.has(cand)) {
            matched = cand
            break
          }
          end--
        }
        if (!matched) {
          failed = true
          break
        }
        subTokens.push({ index: out.length + subTokens.length, id: vocabMap.get(matched)!, text: matched })
        start = end
      }
      if (failed) {
        out.push({ index: out.length, id: unkId ?? 0, text: unkToken ?? '[UNK]' })
      } else {
        for (const t of subTokens) out.push(t)
      }
    }
  }

  const encodeSegmentUnigram = (seg: string, out: EncodedToken[]) => {
    const norm = usesMetaspace ? seg.replace(/ /g, '▁') : seg
    const chars = Array.from(norm)
    const n = chars.length
    if (n === 0) return
    const bestScore = new Array<number>(n + 1).fill(-Infinity)
    const bestPrev = new Array<number>(n + 1).fill(0)
    const bestPiece = new Array<string>(n + 1).fill('')
    bestScore[0] = 0

    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(bestScore[i])) continue
      let matchedAny = false
      let acc = ''
      const maxLen = Math.min(n - i, 32)
      for (let len = 1; len <= maxLen; len++) {
        acc += chars[i + len - 1]
        const sc = unigramScores.get(acc)
        if (sc !== undefined) {
          matchedAny = true
          if (bestScore[i] + sc > bestScore[i + len]) {
            bestScore[i + len] = bestScore[i] + sc
            bestPrev[i + len] = i
            bestPiece[i + len] = acc
          }
        }
      }
      if (!matchedAny) {
        const ch = chars[i]
        if (bestScore[i] - 20 > bestScore[i + 1]) {
          bestScore[i + 1] = bestScore[i] - 20
          bestPrev[i + 1] = i
          bestPiece[i + 1] = ch
        }
      }
    }

    const rev: string[] = []
    let cur = n
    while (cur > 0) {
      rev.push(bestPiece[cur])
      cur = bestPrev[cur]
    }
    rev.reverse()
    for (const piece of rev) {
      const id = vocabMap.get(piece)
      if (id !== undefined) {
        out.push({ index: out.length, id, text: piece })
      } else if (byteFallbackEnabled) {
        const bytes = UTF8_ENC.encode(piece)
        for (let bi = 0; bi < bytes.byteLength; bi++) {
          const hexTok = `<0x${bytes[bi].toString(16).toUpperCase().padStart(2, '0')}>`
          out.push({
            index: out.length,
            id: vocabMap.get(hexTok) ?? unkId ?? 0,
            text: hexTok,
            byteFallback: true,
          })
        }
      } else {
        out.push({ index: out.length, id: unkId ?? 0, text: unkToken ?? '<unk>' })
      }
    }
  }

  const encode = (text: string): TokenizeResult => {
    const tokens: EncodedToken[] = []
    const warnings: string[] = []
    const normalizedInput = usesMetaspace && text.length > 0 && !text.startsWith(' ') && !text.startsWith('▁')
      ? `▁${text}`
      : text
    const segments = splitAddedTokens(normalizedInput, addedSorted)
    for (const seg of segments) {
      if (seg.added) {
        tokens.push({ index: tokens.length, id: seg.added.id, text: seg.text, special: seg.added.special })
        continue
      }
      if (!seg.text) continue
      if (modelType === 'wordpiece') encodeSegmentWordPiece(seg.text, tokens)
      else if (modelType === 'unigram') encodeSegmentUnigram(seg.text, tokens)
      else encodeSegmentBpe(seg.text, tokens, warnings)
    }
    const fert = computeFertility(text, tokens.length)
    return {
      tokens,
      source: 'hf_tokenizer_json',
      modelType,
      vocabSize: vocabMap.size,
      fertilityWords: fert.words,
      fertilityChars: fert.chars,
      warnings,
    }
  }

  const formatChat = (messages: ChatMessage[]) => {
    const rendered = renderSimpleChatTemplate(messages, chatTemplate, bosToken, eosToken)
    return { rendered, tokens: encode(rendered) }
  }

  return {
    repoId,
    modelType,
    vocabSize: vocabMap.size,
    bosToken,
    eosToken,
    unkToken,
    specialTokens: addedSorted.filter((t: { special: boolean }) => t.special).map((t: { content: string }) => t.content),
    chatTemplate,
    encode,
    formatChat,
  }
}

/**
 * Lazily fetch and parse `tokenizer.json` (+ optional `tokenizer_config.json`) from Hugging Face.
 * Returns `null` on 401/403/404 or offline errors so callers can clearly badge simulated fallbacks.
 */
export function fetchHfTokenizer(
  repoId: string,
  options?: { revision?: string; signal?: AbortSignal; fetchFn?: typeof fetch }
): Promise<LoadedHfTokenizer | null> {
  if (!isSafeHfRepoId(repoId)) return Promise.resolve(null)
  const rev = options?.revision ?? 'main'
  const key = `${repoId}@${rev}`
  if (!options?.fetchFn && TOKENIZER_CACHE.has(key)) {
    return TOKENIZER_CACHE.get(key)!
  }
  const fetchFn = options?.fetchFn ?? fetch
  const encRev = encodeHfRevision(rev)
  const p = (async () => {
    try {
      const [tokRes, cfgRes] = await Promise.all([
        fetchFn(`https://huggingface.co/${repoId}/raw/${encRev}/tokenizer.json`, { signal: options?.signal }),
        fetchFn(`https://huggingface.co/${repoId}/raw/${encRev}/tokenizer_config.json`, { signal: options?.signal }),
      ])
      if (!tokRes.ok) return null
      const tokJson = await tokRes.json()
      const cfgJson = cfgRes.ok ? await cfgRes.json() : null
      if (!tokJson || typeof tokJson !== 'object') return null
      return parseHfTokenizer(repoId, tokJson, cfgJson)
    } catch {
      return null
    }
  })()
  if (!options?.fetchFn) {
    TOKENIZER_CACHE.set(key, p)
  }
  return p
}
