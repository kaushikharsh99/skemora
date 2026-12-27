/**
 * Types for the pure-TypeScript Hugging Face `tokenizer.json` engine (`src/engine/tokenizer/`).
 */

export type TokenizerModelType = 'bpe' | 'wordpiece' | 'unigram' | 'simulated'

export interface EncodedToken {
  index: number
  id: number
  text: string
  special?: boolean
  byteFallback?: boolean
}

export interface TokenizeResult {
  tokens: EncodedToken[]
  source: 'hf_tokenizer_json' | 'simulated_fallback'
  modelType: TokenizerModelType
  vocabSize: number
  fertilityWords: number
  fertilityChars: number
  warnings: string[]
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface LoadedHfTokenizer {
  repoId: string
  modelType: Exclude<TokenizerModelType, 'simulated'>
  vocabSize: number
  bosToken: string | null
  eosToken: string | null
  unkToken: string | null
  specialTokens: string[]
  chatTemplate: string | null
  encode(text: string): TokenizeResult
  formatChat(messages: ChatMessage[]): { rendered: string; tokens: TokenizeResult }
}
