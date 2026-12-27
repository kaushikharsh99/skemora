/**
 * Multi-step autoregressive prefill -> decode & KV-cache growth simulator (`#195`).
 * Driven strictly by the parsed `ArchSpec`:
 *   - Linear KV growth (MHA / GQA / MQA)
 *   - Sliding-window eviction cap
 *   - MLA compressed latent KV cache
 *   - O(1) SSM recurrent state (constant memory across decode steps)
 *   - RoPE rotation angle decay across positions
 *   - Optional illustrative speculative decoding / MTP draft tree preview
 */
import type { ArchSpec } from '../spec'

export interface DecodeDraftNode {
  step: number
  token: string
  accepted: boolean
}

export interface DecodeTimelineStep {
  stepIndex: number
  phase: 'prefill' | 'decode'
  seqLen: number
  cachedTokens: number
  evictedTokens: number
  /** KV cache bytes across all attention layers (growing with context, capped by sliding window). */
  kvCacheBytes: number
  /** Constant O(1) recurrent SSM state bytes (0 for pure attention models). */
  ssmStateBytes: number
  totalStateBytes: number
  /** Dominant RoPE rotation angles (radians) for low/mid/high frequency pairs at current position. */
  ropeAnglesRad: { lowFreq: number; midFreq: number; highFreq: number } | null
  /** Optional illustrative draft acceptance trace when MTP / speculative mode is enabled. */
  speculativeDraft?: DecodeDraftNode[]
}

export interface DecodeSimulationResult {
  mode: 'standard_kv' | 'sliding_window' | 'mla_latent' | 'hybrid_ssm' | 'pure_ssm'
  kvPerTokenBytes: number
  ssmConstantBytes: number
  slidingWindow: number | null
  steps: DecodeTimelineStep[]
  /** True when the simulation contains illustrative speculative draft tokens. */
  hasIllustrativeDraft: boolean
}

const DEFAULT_SAMPLE_DRAFTS = ['Paris', ',', 'the', 'capital', 'city', 'of', 'France', '.']

function computeSsmStateBytes(spec: ArchSpec): number {
  const delta = spec.delta
  if (!delta) return 0
  const layers = spec.layer_types
    ? spec.layer_types.filter(t => t === 'linear_attention' || t === 'mamba').length
    : 0
  const effectiveLayers = layers > 0 ? layers : spec.num_layers
  const bpe = spec.kv_cache_dtype === 'F32' ? 4 : 2
  const statePerLayer = delta.valueHeads * delta.keyDim * delta.valueDim
  return Math.max(0, effectiveLayers * statePerLayer * bpe)
}

function computeRopeAngles(spec: ArchSpec, position: number): { lowFreq: number; midFreq: number; highFreq: number } | null {
  const theta = spec.rope_theta
  const headDim = spec.attention.head_dim
  if (!theta || theta <= 0 || !headDim || headDim < 2) return null
  const invFreq = (pairIdx: number) => 1 / Math.pow(theta, (2 * pairIdx) / headDim)
  const mid = Math.floor(headDim / 4)
  const high = Math.max(0, Math.floor(headDim / 2) - 1)
  return {
    lowFreq: Number((position * invFreq(0)).toFixed(4)),
    midFreq: Number((position * invFreq(mid)).toFixed(4)),
    highFreq: Number((position * invFreq(high)).toFixed(4)),
  }
}

export function simulateDecodeTimeline(
  spec: ArchSpec,
  options?: { promptTokens?: number; decodeSteps?: number; speculative?: boolean }
): DecodeSimulationResult {
  const promptTokens = Math.max(1, Math.floor(options?.promptTokens ?? 16))
  const decodeSteps = Math.max(1, Math.min(256, Math.floor(options?.decodeSteps ?? 16)))
  const speculative = Boolean(options?.speculative)

  const kvPerTokenBytes = Math.max(0, spec.kv_cache_per_token_bytes || 0)
  const ssmConstantBytes = computeSsmStateBytes(spec)
  const slidingWindow = spec.attention.sliding_window && spec.attention.sliding_window > 0 ? spec.attention.sliding_window : null

  const mode: DecodeSimulationResult['mode'] =
    kvPerTokenBytes === 0 && ssmConstantBytes > 0
      ? 'pure_ssm'
      : ssmConstantBytes > 0
        ? 'hybrid_ssm'
        : spec.attention.mla
          ? 'mla_latent'
          : slidingWindow !== null
            ? 'sliding_window'
            : 'standard_kv'

  const steps: DecodeTimelineStep[] = []

  const buildStep = (stepIndex: number, phase: 'prefill' | 'decode', seqLen: number): DecodeTimelineStep => {
    const cachedTokens = slidingWindow !== null ? Math.min(seqLen, slidingWindow) : seqLen
    const evictedTokens = Math.max(0, seqLen - cachedTokens)
    const kvCacheBytes = cachedTokens * kvPerTokenBytes
    const totalStateBytes = kvCacheBytes + ssmConstantBytes
    const speculativeDraft = speculative && phase === 'decode'
      ? [
          { step: stepIndex, token: DEFAULT_SAMPLE_DRAFTS[(stepIndex - 1) % DEFAULT_SAMPLE_DRAFTS.length], accepted: true },
          { step: stepIndex + 1, token: DEFAULT_SAMPLE_DRAFTS[stepIndex % DEFAULT_SAMPLE_DRAFTS.length], accepted: stepIndex % 3 !== 0 },
        ]
      : undefined
    return {
      stepIndex,
      phase,
      seqLen,
      cachedTokens,
      evictedTokens,
      kvCacheBytes,
      ssmStateBytes: ssmConstantBytes,
      totalStateBytes,
      ropeAnglesRad: computeRopeAngles(spec, seqLen - 1),
      ...(speculativeDraft ? { speculativeDraft } : {}),
    }
  }

  steps.push(buildStep(0, 'prefill', promptTokens))
  for (let i = 1; i <= decodeSteps; i++) {
    steps.push(buildStep(i, 'decode', promptTokens + i))
  }

  return {
    mode,
    kvPerTokenBytes,
    ssmConstantBytes,
    slidingWindow,
    steps,
    hasIllustrativeDraft: speculative,
  }
}
