/**
 * Tier-2 Subfamily Commonality Extractor.
 * Derives shared pipeline structure, computational mechanisms, tensor naming conventions,
 * and architectural invariants once per subfamily instead of duplicating them per model.
 */
import type {
  DomainClassification,
  DomainFamilyId,
  SubfamilyCatalogEntry,
} from './types'
import { getCatalogSubfamilies, getDomainFamilyMeta } from '../../modular/evidence/domainClassifier'

export interface SubfamilyCommonTraits {
  subfamilyId: string
  title: string
  domainFamily: DomainFamilyId
  domainLabel: string
  priority: string
  status: string
  usesNativeRenderer: boolean
  pipelineSummary: string[]
  stageBadges: Array<{ id: string; label: string; opKind: string; badge: string }>
  sharedMechanisms: string[]
  tensorConventions: string[]
  generativeParadigms: string[]
  trainingObjectives: string[]
  aliasCount: number
}

const MECHANISM_HINTS: Array<[RegExp, string]> = [
  [/mla|latent attention/i, 'Multi-Head Latent Attention (low-rank KV compression)'],
  [/moe|mixture[-_ ]of[-_ ]experts|sparse[-_ ]expert/i, 'Sparse Top-K Mixture-of-Experts routing'],
  [/linear|deltanet|gla|rwkv|xlstm/i, 'Sub-quadratic linear recurrence / gated state updates'],
  [/mamba|ssm|state[-_ ]space/i, 'Selective State-Space Sequence Mixer (O(N) scan)'],
  [/flow|rectified/i, 'Rectified-Flow / Continuous Flow-Matching ODE denoising'],
  [/mmdit/i, 'Dual-stream MMDiT joint image-text attention'],
  [/unet|u-net/i, 'Multi-scale encoder-decoder U-Net with skip connections'],
  [/vae|autoencoder|vqgan|rvq|fsq/i, 'Discrete / continuous latent spatial or acoustic tokenizer'],
  [/triplane|gaussian|splat|nerf|sdf/i, 'Explicit or implicit 3D geometric field representation'],
  [/pairformer|triangle|alphafold|boltz/i, '1D sequence + 2D pairwise triangle multiplicative updates'],
  [/fourier|fno|spectral|mesh/i, 'Spectral FFT / irregular mesh neural operator'],
  [/pfn|tabular|tree|boost/i, 'Feature-column permutation-invariant or additive split learning'],
  [/two[-_ ]tower|cross[-_ ]feature|ranker|rerank/i, 'Multi-tower ANN candidate retrieval & cross-feature ranking'],
  [/vla|action[-_ ]chunk|action[-_ ]policy/i, 'Multimodal perception conditioned continuous action chunking'],
  [/conformer|transducer|ctc|whisper/i, 'Convolutional-augmented acoustic encoder + alignment decoding'],
]

export function extractSubfamilyCommonTraits(
  subfamilyId: string,
  classification?: DomainClassification | null
): SubfamilyCommonTraits {
  const catalog = getCatalogSubfamilies()
  const entry: SubfamilyCatalogEntry | undefined = catalog.find(s => s.id === subfamilyId)
  const family: DomainFamilyId = entry?.domainFamily ?? classification?.domainFamily ?? 'text'
  const famMeta = getDomainFamilyMeta(family)

  const stages = entry?.stages ?? []
  const stageBadges = stages.map(st => ({
    id: st.id,
    label: st.label,
    opKind: st.opKind,
    badge: st.badge ?? st.opKind,
  }))

  const pipelineSummary = stageBadges.map(s => s.label)
  const corpus = `${subfamilyId} ${entry?.title ?? ''} ${stages.map(s => `${s.label} ${s.summary}`).join(' ')}`
  const sharedMechanisms = MECHANISM_HINTS.filter(([re]) => re.test(corpus)).map(([, desc]) => desc)
  if (sharedMechanisms.length === 0) {
    sharedMechanisms.push(
      entry?.usesNativeTransformerRenderer
        ? 'Native Transformer block stack with shared norm/mask/MLP rules'
        : `${famMeta.shortLabel} composable stage pipeline shared across family members`
    )
  }

  return {
    subfamilyId,
    title: entry?.title ?? classification?.subfamilyLabel ?? `${famMeta.shortLabel} Architecture`,
    domainFamily: family,
    domainLabel: famMeta.label,
    priority: entry?.priority ?? 'P2',
    status: entry?.status ?? 'declarative_preview',
    usesNativeRenderer: Boolean(entry?.usesNativeTransformerRenderer),
    pipelineSummary,
    stageBadges,
    sharedMechanisms,
    tensorConventions: (entry?.tensorPatterns ?? []).slice(0, 6),
    generativeParadigms: entry?.generativeParadigms ?? classification?.generativeParadigms ?? [],
    trainingObjectives: entry?.trainingObjectives ?? classification?.trainingObjectives ?? [],
    aliasCount:
      (entry?.modelTypes?.length ?? 0) +
      (entry?.architectures?.length ?? 0) +
      (entry?.diffusersClasses?.length ?? 0) +
      (entry?.repoKeywords?.length ?? 0),
  }
}
