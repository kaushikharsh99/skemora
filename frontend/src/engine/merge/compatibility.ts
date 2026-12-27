/**
 * Merge compatibility pre-flight analyzer for MergeKit-style operations:
 * Linear, SLERP, TIES, DARE, and Task Arithmetic across 2..N checkpoints.
 */
import type { TensorInfo } from '../../graph/types'
import type { ArchSpec } from '../spec'

export type MergeMethod = 'linear' | 'slerp' | 'ties' | 'dare' | 'task_arithmetic'
export type MergeIssueSeverity = 'blocker' | 'warning' | 'info'

export interface MergeCandidate {
  id: string
  spec: ArchSpec
  tensors?: TensorInfo[]
}

export interface MergeCompatibilityIssue {
  code:
    | 'model_count'
    | 'vocab_mismatch'
    | 'embed_shape_mismatch'
    | 'hidden_size_mismatch'
    | 'intermediate_size_mismatch'
    | 'layer_count_mismatch'
    | 'attention_heads_mismatch'
    | 'kv_heads_mismatch'
    | 'head_dim_mismatch'
    | 'tied_embeddings_conflict'
    | 'rope_mismatch'
    | 'positional_mismatch'
    | 'dtype_skew'
    | 'quantization_conflict'
    | 'tensor_key_mismatch'
  severity: MergeIssueSeverity
  message: string
  values?: Record<string, string | number | boolean | null>
}

export interface MergeCompatibilityReport {
  method: MergeMethod
  compatible: boolean
  blockers: MergeCompatibilityIssue[]
  warnings: MergeCompatibilityIssue[]
  info: MergeCompatibilityIssue[]
  issues: MergeCompatibilityIssue[]
}

function uniqueValues<T>(items: T[]): T[] {
  return Array.from(new Set(items))
}

function summarizeMap(models: MergeCandidate[], pick: (m: MergeCandidate) => string | number | boolean | null): Record<string, string | number | boolean | null> {
  const out: Record<string, string | number | boolean | null> = {}
  for (const m of models) out[m.id] = pick(m)
  return out
}

function findEmbedShape(tensors?: TensorInfo[]): string | null {
  if (!tensors || tensors.length === 0) return null
  const emb = tensors.find(
    t => t.shape?.length === 2 && /(?:^|\.)(?:embed_tokens|wte|tok_embeddings|word_embeddings)\.weight$/.test(t.name)
  )
  return emb?.shape ? `[${emb.shape[0]}, ${emb.shape[1]}]` : null
}

/**
 * Analyze structural and precision compatibility before merging 2..N checkpoints.
 */
export function analyzeMergeCompatibility(
  models: MergeCandidate[],
  method: MergeMethod = 'linear'
): MergeCompatibilityReport {
  const issues: MergeCompatibilityIssue[] = []

  if (models.length < 2) {
    issues.push({
      code: 'model_count',
      severity: 'blocker',
      message: 'Merging requires at least 2 checkpoints.',
    })
  } else if (method === 'slerp' && models.length !== 2) {
    issues.push({
      code: 'model_count',
      severity: 'blocker',
      message: `SLERP supports exactly 2 checkpoints (received ${models.length}). Use Linear, TIES, or DARE for 3+ models.`,
    })
  }

  if (models.length >= 2) {
    const vocabs = uniqueValues(models.map(m => m.spec.vocab_size))
    if (vocabs.length > 1) {
      issues.push({
        code: 'vocab_mismatch',
        severity: 'blocker',
        message: `Vocabulary sizes differ (${vocabs.join(' vs ')}); embedding and lm_head matrices cannot be merged directly.`,
        values: summarizeMap(models, m => m.spec.vocab_size),
      })
    }

    const embedShapes = models.map(m => findEmbedShape(m.tensors)).filter((x): x is string => x !== null)
    if (embedShapes.length >= 2 && uniqueValues(embedShapes).length > 1) {
      issues.push({
        code: 'embed_shape_mismatch',
        severity: 'blocker',
        message: `Embedding tensor shapes differ (${uniqueValues(embedShapes).join(' vs ')}).`,
        values: summarizeMap(models, m => findEmbedShape(m.tensors)),
      })
    }

    const hiddens = uniqueValues(models.map(m => m.spec.hidden_size))
    if (hiddens.length > 1) {
      issues.push({
        code: 'hidden_size_mismatch',
        severity: 'blocker',
        message: `Hidden dimensions differ (${hiddens.join(' vs ')}); layer tensors are incompatible.`,
        values: summarizeMap(models, m => m.spec.hidden_size),
      })
    }

    const inters = uniqueValues(models.map(m => m.spec.intermediate_size))
    if (inters.length > 1) {
      issues.push({
        code: 'intermediate_size_mismatch',
        severity: 'blocker',
        message: `FFN intermediate sizes differ (${inters.join(' vs ')}); MLP weights cannot be merged directly.`,
        values: summarizeMap(models, m => m.spec.intermediate_size),
      })
    }

    const layers = uniqueValues(models.map(m => m.spec.num_layers))
    if (layers.length > 1) {
      issues.push({
        code: 'layer_count_mismatch',
        severity: method === 'task_arithmetic' ? 'warning' : 'blocker',
        message: `Layer counts differ (${layers.join(' vs ')}); ${method.toUpperCase()} expects aligned layer stacks (consider passthrough slicing).`,
        values: summarizeMap(models, m => m.spec.num_layers),
      })
    }

    const qHeads = uniqueValues(models.map(m => m.spec.attention.num_heads))
    if (qHeads.length > 1) {
      issues.push({
        code: 'attention_heads_mismatch',
        severity: 'blocker',
        message: `Attention head counts differ (${qHeads.join(' vs ')}).`,
        values: summarizeMap(models, m => m.spec.attention.num_heads),
      })
    }

    const kvHeads = uniqueValues(models.map(m => m.spec.attention.num_kv_heads))
    if (kvHeads.length > 1) {
      issues.push({
        code: 'kv_heads_mismatch',
        severity: 'blocker',
        message: `KV head / GQA group counts differ (${kvHeads.join(' vs ')}).`,
        values: summarizeMap(models, m => m.spec.attention.num_kv_heads),
      })
    }

    const headDims = uniqueValues(models.map(m => m.spec.attention.head_dim))
    if (headDims.length > 1) {
      issues.push({
        code: 'head_dim_mismatch',
        severity: 'blocker',
        message: `Attention head dimensions differ (${headDims.join(' vs ')}).`,
        values: summarizeMap(models, m => m.spec.attention.head_dim),
      })
    }

    const tiedFlags = uniqueValues(models.map(m => Boolean(m.spec.tied_embeddings)))
    if (tiedFlags.length > 1) {
      issues.push({
        code: 'tied_embeddings_conflict',
        severity: 'warning',
        message: 'Tied embedding settings conflict across checkpoints; verify lm_head handling before merging.',
        values: summarizeMap(models, m => Boolean(m.spec.tied_embeddings)),
      })
    }

    const posTypes = uniqueValues(models.map(m => m.spec.positional))
    if (posTypes.length > 1) {
      issues.push({
        code: 'positional_mismatch',
        severity: 'blocker',
        message: `Positional encoding schemes differ (${posTypes.join(' vs ')}).`,
        values: summarizeMap(models, m => m.spec.positional),
      })
    }

    const ropeThetas = uniqueValues(models.map(m => m.spec.rope_theta).filter((x): x is number => x != null))
    if (ropeThetas.length > 1) {
      issues.push({
        code: 'rope_mismatch',
        severity: 'warning',
        message: `RoPE base frequencies differ (${ropeThetas.join(' vs ')}); merged model may require context recalibration.`,
        values: summarizeMap(models, m => m.spec.rope_theta ?? null),
      })
    }

    const dtypes = uniqueValues(
      models.map(m => (m.spec.checkpoint_dtype ?? m.spec.kv_cache_dtype ?? '').toUpperCase()).filter(Boolean)
    )
    if (dtypes.length > 1) {
      issues.push({
        code: 'dtype_skew',
        severity: 'warning',
        message: `Checkpoint precisions differ (${dtypes.join(' vs ')}); upcast to common FP16/BF16/FP32 before merging.`,
        values: summarizeMap(models, m => m.spec.checkpoint_dtype ?? m.spec.kv_cache_dtype ?? null),
      })
    }

    const quants = models.map(m => m.spec.quantization?.method ?? 'none')
    if (quants.some(q => q !== 'none')) {
      const uniqueQ = uniqueValues(quants)
      const isMixedOrPacked = uniqueQ.length > 1 || uniqueQ.some(q => q !== 'fp8')
      issues.push({
        code: 'quantization_conflict',
        severity: isMixedOrPacked ? 'blocker' : 'warning',
        message:
          uniqueQ.length > 1
            ? `Mixed quantization schemes detected (${uniqueQ.join(' vs ')}); dequantize all checkpoints to FP16/BF16 before merging.`
            : `Checkpoints are quantized (${uniqueQ[0]}); dequantize before running ${method.toUpperCase()} weight arithmetic.`,
        values: summarizeMap(models, m => m.spec.quantization?.method ?? 'none'),
      })
    }

    // Optional tensor key overlap check when headers are available
    const tensorSets = models
      .filter(m => m.tensors && m.tensors.length > 0)
      .map(m => ({ id: m.id, keys: new Set(m.tensors!.map(t => t.name)) }))
    if (tensorSets.length >= 2) {
      const base = tensorSets[0].keys
      const other = tensorSets[1].keys
      let shared = 0
      for (const k of base) if (other.has(k)) shared++
      const union = base.size + other.size - shared
      if (union > 0 && shared < union) {
        const missingPct = Math.round(((union - shared) / union) * 100)
        issues.push({
          code: 'tensor_key_mismatch',
          severity: missingPct > 20 ? 'blocker' : 'warning',
          message: `${union - shared} of ${union} tensor key(s) differ (${missingPct}% mismatch) between '${tensorSets[0].id}' and '${tensorSets[1].id}'.`,
        })
      }
    }
  }

  const blockers = issues.filter(i => i.severity === 'blocker')
  const warnings = issues.filter(i => i.severity === 'warning')
  const info = issues.filter(i => i.severity === 'info')
  return {
    method,
    compatible: blockers.length === 0,
    blockers,
    warnings,
    info,
    issues,
  }
}
