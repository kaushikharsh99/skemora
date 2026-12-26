/**
 * Selective State-Space (Mamba / Mamba-2), Linear RNN (RWKV / xLSTM / RecurrentGemma),
 * Short-Conv Hybrid (LFM2 / LFM3), and Hybrid SSM+Transformer (Jamba / Nemotron-H / Falcon-H1 / StripedHyena) plugin.
 */
import type { ArchFamilyPlugin } from './types'

export const ssmAndHybridFamily: ArchFamilyPlugin = {
  id: 'ssm_and_hybrid',
  modelTypes: [
    'mamba', 'mamba2', 'falcon_mamba', 'jamba', 'falcon_h1', 'nemotron_h', 'nemotron_h_omni',
    'granitemoehybrid', 'bailing_hybrid', 'lfm2', 'lfm2_moe', 'lfm3',
    'xlstm', 'rwkv6', 'rwkv7', 'recurrent_gemma', 'stripedhyena', 'minimax_m1', 'minimax_text_01',
  ],
  architectures: [
    'MambaForCausalLM', 'Mamba2ForCausalLM', 'JambaForCausalLM', 'FalconH1ForCausalLM',
    'NemotronHForCausalLM', 'Lfm2ForCausalLM', 'Rwkv6ForCausalLM', 'Rwkv7ForCausalLM', 'RecurrentGemmaForCausalLM',
  ],
  applyTextOverrides({ mt, cfg, layers }) {
    const patternRaw = cfg.hybrid_override_pattern ?? cfg.layers_block_type ?? cfg.layer_types
    let layerTypes: string[] | null = Array.isArray(cfg.layer_types) ? cfg.layer_types : null
    const mapBlockCode = (ch: string) =>
      ch === '*' || ch === 'A' || ch === 'attention'
        ? 'attention'
        : ch === 'M' || ch === 'S' || ch === 'mamba' || ch === 'ssm'
          ? 'ssm'
          : ch === 'E' || ch === 'moe'
            ? 'moe'
            : 'mlp'
    if (!layerTypes && Array.isArray(patternRaw) && patternRaw.length > 0) {
      layerTypes = patternRaw.map(v => mapBlockCode(String(v)))
    } else if (!layerTypes && typeof patternRaw === 'string' && patternRaw.length > 0) {
      layerTypes = patternRaw.split('').map(mapBlockCode)
    } else if (!layerTypes && mt === 'jamba' && layers && layers > 0) {
      const period = Number(cfg.attn_layer_period)
      const offset = Number(cfg.attn_layer_offset ?? 0)
      if (Number.isInteger(period) && period > 0) {
        layerTypes = Array.from({ length: layers }, (_, i) =>
          (i - offset) >= 0 && (i - offset) % period === 0 ? 'attention' : 'ssm'
        )
      }
    } else if (!layerTypes && mt.startsWith('lfm') && layers) {
      layerTypes = Array.from({ length: layers }, (_, i) => (i % 4 === 2 ? 'full_attention' : 'short_conv'))
    }
    const isPureSsm = mt === 'mamba' || mt === 'mamba2' || mt === 'falcon_mamba' || mt.startsWith('rwkv') || mt === 'xlstm' || mt === 'recurrent_gemma'
    if (!layerTypes && isPureSsm && layers && layers > 0) {
      layerTypes = Array.from({ length: layers }, () => 'ssm')
    }
    const stateSize = Number(cfg.state_size ?? cfg.ssm_state_size ?? cfg.d_state ?? 0)
    const stateNote = stateSize > 0 ? ` · fixed recurrent state_size=${stateSize}` : ''
    return {
      normTypeDefault: 'rmsnorm',
      positional: isPureSsm ? 'nope' : 'rope',
      isGatedMlp: true,
      intermediateKeys: ['ssm_cfg_d_inner'],
      ...(layerTypes ? { layerTypes } : {}),
      diffNote: isPureSsm
        ? `O(1)-state recurrent ${mt.toUpperCase()} selective scan / linear state mixing${stateNote}`
        : `Hybrid multi-operator layer schedule (${mt})${stateNote}`,
    }
  },
}
