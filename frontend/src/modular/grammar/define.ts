import type { ModelEvidence } from '../evidence/types'
import type { DeclarativeArchitectureSpec, DeclarativeBranchSpec } from './types'

interface CompiledGrammarMatch {
  required: Array<RegExp | null>
  optional: Array<RegExp | null>
  forbidden: Array<RegExp | null>
}

export const DECLARATIVE_ARCH_REGISTRY = new Map<string, DeclarativeArchitectureSpec>()
const COMPILED_MATCH_CACHE = new Map<string, CompiledGrammarMatch>()

function compileGrammarPattern(pattern: string): RegExp | null {
  try {
    return new RegExp(pattern, 'i')
  } catch {
    return null
  }
}

export function defineArchitecture(spec: DeclarativeArchitectureSpec): DeclarativeArchitectureSpec {
  const normalized: DeclarativeArchitectureSpec = {
    ...spec,
    match: {
      modelTypes: spec.match.modelTypes?.map(m => m.toLowerCase()),
      requiredTensors: spec.match.requiredTensors,
      optionalTensors: spec.match.optionalTensors,
      forbiddenTensors: spec.match.forbiddenTensors,
    },
    branches: spec.branches ? [...spec.branches] : undefined,
  }
  DECLARATIVE_ARCH_REGISTRY.set(spec.id, normalized)
  COMPILED_MATCH_CACHE.set(spec.id, {
    required: (normalized.match.requiredTensors ?? []).map(compileGrammarPattern),
    optional: (normalized.match.optionalTensors ?? []).map(compileGrammarPattern),
    forbidden: (normalized.match.forbiddenTensors ?? []).map(compileGrammarPattern),
  })
  return normalized
}

export function getDeclarativeArchitecture(id: string): DeclarativeArchitectureSpec | undefined {
  return DECLARATIVE_ARCH_REGISTRY.get(id)
}

export function listDeclarativeArchitectures(): DeclarativeArchitectureSpec[] {
  return Array.from(DECLARATIVE_ARCH_REGISTRY.values())
}

export function matchDeclarativeArchitecture(evidence: ModelEvidence): DeclarativeArchitectureSpec | null {
  const modelType = String(evidence.rawConfig?.model_type ?? '').trim().toLowerCase()
  const tensorKeys = evidence.schedule.allTensors.map(t => t.key)

  let best: DeclarativeArchitectureSpec | null = null
  let bestScore = -1

  for (const spec of DECLARATIVE_ARCH_REGISTRY.values()) {
    const { modelTypes, requiredTensors } = spec.match
    const compiled = COMPILED_MATCH_CACHE.get(spec.id)
    if (!compiled) continue

    if (compiled.forbidden.some(re => re !== null && tensorKeys.some(k => re.test(k)))) {
      continue
    }

    const hasModelTypeRule = Boolean(modelTypes?.length)
    const typeMatched = Boolean(hasModelTypeRule && modelType && modelTypes!.includes(modelType))
    const hasRequiredRule = Boolean(requiredTensors?.length)
    const reqMatched = hasRequiredRule
      ? compiled.required.every(re => re !== null && tensorKeys.some(k => re.test(k)))
      : false

    if (hasModelTypeRule && !typeMatched) continue
    if (hasRequiredRule && !reqMatched) continue
    if (!typeMatched && !reqMatched) continue

    let score = (typeMatched ? 10 : 0) + (reqMatched ? requiredTensors!.length * 4 : 0)
    if (compiled.optional.length > 0) {
      score += compiled.optional.filter(re => re !== null && tensorKeys.some(k => re.test(k))).length
    }

    if (score > bestScore) {
      bestScore = score
      best = spec
    }
  }

  return best
}

export function collectDeclarativeBranches(
  declarative: DeclarativeArchitectureSpec | null,
  showcaseBranches?: DeclarativeBranchSpec[],
): DeclarativeBranchSpec[] {
  const byId = new Map<string, DeclarativeBranchSpec>()
  for (const b of declarative?.branches ?? []) {
    byId.set(b.id, b)
  }
  for (const b of showcaseBranches ?? []) {
    byId.set(b.id, b)
  }
  return Array.from(byId.values())
}
