/**
 * Safe tensor pattern matching and exclusive stage attribution for the 268-subfamily catalog.
 *
 * Prevents:
 *  - Unescaped `.` characters in dotted tensor keys behaving as regex wildcards.
 *  - Ultra-short literals (`nn`, `p`, `w`, `q`, `H`, `W`, `fc`, `up`) matching inside unrelated words.
 *  - Double-counting a single tensor's `numel` across multiple stages in `verifiedParams`.
 */
import type { TensorInfo } from '../../graph/types'

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function isSimpleLiteral(pat: string): boolean {
  return /^[A-Za-z0-9_.\-/]+$/.test(pat)
}

/**
 * Compiles a catalog `tensorPatterns` entry into a safe, segment-aware case-insensitive `RegExp`.
 * Dotted literals escape `.`; short literals (<= 3 chars) require token/segment boundaries.
 */
export function compileSafeTensorPattern(raw: string): RegExp {
  const pat = raw.trim()
  if (!pat) return /(?!)/

  if (isSimpleLiteral(pat)) {
    const escaped = escapeRegExp(pat)
    if (pat.length <= 3 || !/[._/\-]/.test(pat)) {
      return new RegExp(`(?:^|[._/\\-])${escaped}(?:$|[._/\\-])`, 'i')
    }
    return new RegExp(`(?:^|[._/\\-])${escaped}`, 'i')
  }

  // Pattern uses explicit regex syntax: escape bare dots only where not followed by quantifier.
  const sanitized = pat.replace(/(?<!\\)\.(?![*+?{])/g, '\\.')
  try {
    return new RegExp(sanitized, 'i')
  } catch {
    return new RegExp(escapeRegExp(pat), 'i')
  }
}

function patternSpecificity(raw: string, matchText: string): number {
  const cleaned = raw.trim()
  const literalLen = cleaned.replace(/[^A-Za-z0-9_]/g, '').length
  const hasSep = /[._/\-]/.test(cleaned) ? 10 : 0
  const anchored = cleaned.startsWith('^') || cleaned.endsWith('$') ? 8 : 0
  return literalLen * 2 + hasSep + anchored + Math.min(8, matchText.length * 0.25)
}

export interface StagePatternSpec {
  id: string
  tensorPatterns?: string[]
}

/**
 * Assigns each tensor exclusively to at most one stage (highest pattern specificity wins;
 * ties break by stage order) so verified parameter totals are never double-counted across stages.
 */
export function assignTensorsExclusively(
  stages: StagePatternSpec[],
  tensors: TensorInfo[],
): Map<string, TensorInfo[]> {
  const out = new Map<string, TensorInfo[]>()
  for (const st of stages) out.set(st.id, [])
  if (tensors.length === 0) return out

  const compiled = stages.map(st => ({
    id: st.id,
    matchers: (st.tensorPatterns ?? []).map(raw => ({
      raw,
      re: compileSafeTensorPattern(raw),
    })),
  }))

  for (const tensor of tensors) {
    let bestStageId: string | null = null
    let bestScore = -1

    for (const st of compiled) {
      if (st.matchers.length === 0) continue
      let stageBest = -1
      for (const m of st.matchers) {
        const hit = m.re.exec(tensor.name)
        if (!hit) continue
        const score = patternSpecificity(m.raw, hit[0])
        if (score > stageBest) stageBest = score
      }
      if (stageBest > bestScore) {
        bestScore = stageBest
        bestStageId = st.id
      }
    }

    if (bestStageId) out.get(bestStageId)!.push(tensor)
  }

  return out
}

export function sumVerifiedTensorParams(tensors: TensorInfo[]): number | null {
  let sum = 0
  let hasShape = false
  for (const t of tensors) {
    if (t.category !== 'quant_scale' && t.numel != null && t.is_verified_shape !== false) {
      sum += t.numel
      hasShape = true
    }
  }
  return hasShape ? sum : null
}
