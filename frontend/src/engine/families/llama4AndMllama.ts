/**
 * Meta LLaMA / Mllama / LLaMA-4 native family plugin.
 * Handles classic Llama RoPE decoders, Mllama gated cross-attention vision-language bridges,
 * and LLaMA-4 iRoPE interleaved chunked attention + NoPE global layers + shared/routed MoE.
 */
import type { ArchFamilyPlugin } from './types'

export const llama4AndMllamaFamily: ArchFamilyPlugin = {
  id: 'llama4_and_mllama',
  modelTypes: ['llama', 'mllama', 'llama4', 'llama4_text'],
  architectures: ['LlamaForCausalLM', 'MllamaForConditionalGeneration', 'Llama4ForConditionalGeneration', 'Llama4ForCausalLM'],
  applyTextOverrides({ mt, cfg, layers }) {
    const isLlama4 = mt.startsWith('llama4')
    const hasChunked = Boolean(cfg.attention_chunk_size) || Array.isArray(cfg.no_rope_layers)
    const ropeLayers = Array.isArray(cfg.no_rope_layers)
      ? cfg.no_rope_layers.map((v: any) => Boolean(v))
      : undefined

    return {
      isGatedMlp: true,
      normTypeDefault: 'rmsnorm',
      positional: 'rope',
      slidingWindowKeys: ['attention_chunk_size'],
      ...(ropeLayers ? { ropeLayers } : {}),
      ...(isLlama4 && layers && hasChunked && !cfg.layer_types
        ? {
            slidingPattern: 'iRoPE chunked local + NoPE global',
            layerTypes: Array.from({ length: layers }, (_, i) =>
              Array.isArray(cfg.no_rope_layers) && !cfg.no_rope_layers[i] ? 'full_attention' : 'chunked_attention'
            ),
          }
        : {}),
    }
  },
  buildFusion(rawCfg) {
    const mt = String(rawCfg.model_type || '').toLowerCase()
    if (mt === 'mllama') {
      // The VLM estimator counts these scheduled layers once during fusion.
      const textCfg = rawCfg.text_config ?? rawCfg
      return {
        strategy: 'cross_attention',
        cross_attention_layers: Array.isArray(textCfg.cross_attention_layers) ? textCfg.cross_attention_layers : [],
        image_token_bidirectional: true,
        mrope_section: null,
        image_token_index: rawCfg.image_token_index ?? null,
      }
    }
    if (mt === 'llama4') {
      return {
        strategy: 'token_concat',
        cross_attention_layers: [],
        image_token_bidirectional: true,
        mrope_section: null,
        image_token_index: rawCfg.image_token_index ?? null,
      }
    }
    return null
  },
}
