import type { FlowStage } from '../../engine/semantic/flowSimulation'
import type { ArchSpec } from '../../engine/spec'
import { listBlockPlugins } from '../blocks'
import type { BlockGraphIR } from '../graph/types'
import { deriveChoreographyForTimeline, inferMotionPrimitive } from './mapper'
import type { ChoreographyStep } from './types'

export type DataProbeModality = 'text' | 'vision' | 'vlm' | 'diffusion' | 'audio' | 'domain'

export interface DataProbeTransition {
  stageId: string
  inShape: string
  outShape: string
  summary: string
}

export interface DataProbe {
  modality: DataProbeModality
  sampleLabel: string
  initialShape: string
  transitions: DataProbeTransition[]
}

export interface DirectedFlowStage extends FlowStage {
  noveltyScore?: 1 | 2 | 3
  isSignatureInnovation?: boolean
  signatureLabel?: string
}

export interface DirectedChoreographyResult {
  timeline: DirectedFlowStage[]
  steps: ChoreographyStep[]
  dataProbe: DataProbe
}

const SIGNATURE_STAGE_PATTERNS: Array<{ pattern: RegExp; blockId?: string; label: string }> = [
  { pattern: /^mla_/, blockId: 'block.mla', label: 'Multi-Head Latent Attention' },
  { pattern: /^moe_/, blockId: 'block.moe', label: 'Sparse Mixture-of-Experts' },
  { pattern: /^delta_/, blockId: 'block.ssm', label: 'Gated DeltaNet Linear State' },
  { pattern: /^dit_|mmdit/, blockId: 'block.dit', label: 'AdaLN-Zero Flow Diffusion' },
  { pattern: /qk_norm/, label: 'QK-Norm Stability' },
  { pattern: /^proj_spatial_merge|^projector_merger/, label: 'Visual Spatial Merger' },
  { pattern: /^branch_/, label: 'Declarative Side Branch' },
]

function resolveProbeIdentity(spec: ArchSpec, stages: FlowStage[]): { modality: DataProbeModality; sampleLabel: string; initialShape: string } {
  const family = spec.domainClassification?.domainFamily
  const isDiffusion = Boolean(
    spec.subfamilyGraph?.nodes.some(
      n => n.componentKind === 'dit_block' || n.componentKind === 'unet_down' || n.componentKind === 'vae_encoder',
    ),
  )
  const H = spec.hidden_size || 768
  if (isDiffusion) {
    const f = spec.vae_downsample_factor && spec.vae_downsample_factor > 0 ? spec.vae_downsample_factor : 8
    const lat = Math.max(32, Math.round(1024 / f))
    const isDit = Boolean(spec.subfamilyGraph?.nodes.some(n => n.componentKind === 'dit_block')) || /flux|sd3|dit/i.test(spec.name)
    const latentCh = isDit ? 16 : 4
    return {
      modality: 'diffusion',
      sampleLabel: `Noisy latent z_t + prompt ("a sunlit mountain peak")`,
      initialShape: `[1, ${latentCh}, ${lat}, ${lat}]`,
    }
  }
  if (family === 'audio') {
    return {
      modality: 'audio',
      sampleLabel: 'Audio waveform / Mel frame (24 kHz)',
      initialShape: stages[0]?.tensorShape || '[1, 80, T_frames]',
    }
  }
  if (spec.modality === 'vlm') {
    const imgSz = typeof spec.vision?.image_size === 'number' ? spec.vision.image_size : 448
    return {
      modality: 'vlm',
      sampleLabel: `Image (${imgSz}x${imgSz} RGB) + "Describe"`,
      initialShape: stages[0]?.tensorShape || `[1, 3, ${imgSz}, ${imgSz}]`,
    }
  }
  if (spec.modality === 'vision') {
    const imgSz = typeof spec.vision?.image_size === 'number' ? spec.vision.image_size : 384
    return {
      modality: 'vision',
      sampleLabel: `Image frame (${imgSz}x${imgSz} RGB)`,
      initialShape: stages[0]?.tensorShape || `[1, 3, ${imgSz}, ${imgSz}]`,
    }
  }
  if (family && family !== 'text') {
    return {
      modality: 'domain',
      sampleLabel: `${spec.domainClassification?.subfamilyLabel ?? family} sample`,
      initialShape: stages[0]?.tensorShape || `[1, N, ${H}]`,
    }
  }
  return {
    modality: 'text',
    sampleLabel: '"Paris"',
    initialShape: '[1, S] token IDs',
  }
}

function classifyNoveltyForStage(
  stage: FlowStage,
  spec: ArchSpec,
  highlightBlockIds: Set<string>,
): { noveltyScore: 1 | 2 | 3; isSignatureInnovation: boolean; signatureLabel?: string } {
  const pluginsById = new Map(listBlockPlugins().map(p => [p.id, p]))
  const idLower = stage.id.toLowerCase()

  if (idLower.startsWith('branch_')) {
    const br = spec.side_branches?.find(b => `branch_${b.id.toLowerCase()}` === idLower)
    return {
      noveltyScore: 3,
      isSignatureInnovation: true,
      signatureLabel: br?.badge || br?.label || 'Side Branch',
    }
  }

  for (const sig of SIGNATURE_STAGE_PATTERNS) {
    if (sig.pattern.test(idLower)) {
      if (sig.blockId === 'block.moe' || idLower.startsWith('moe_')) {
        const pluginNovelty = pluginsById.get('block.moe')?.noveltyScore ?? 3
        if (pluginNovelty >= 3 || highlightBlockIds.has('block.moe')) {
          return { noveltyScore: 3, isSignatureInnovation: true, signatureLabel: sig.label }
        }
      }
      if (sig.blockId) {
        const p = pluginsById.get(sig.blockId)
        if ((p?.noveltyScore ?? 2) >= 3 || highlightBlockIds.has(sig.blockId)) {
          return { noveltyScore: 3, isSignatureInnovation: true, signatureLabel: sig.label }
        }
      } else {
        if (idLower.includes('projector_merger') && (spec.projector?.spatial_merge_size ?? 1) <= 1) {
          return { noveltyScore: 2, isSignatureInnovation: false }
        }
        return { noveltyScore: 3, isSignatureInnovation: true, signatureLabel: sig.label }
      }
    }
  }

  if (stage.richMeta?.componentKind === 'dit_block') {
    return { noveltyScore: 3, isSignatureInnovation: true, signatureLabel: 'AdaLN-Zero DiT' }
  }
  if (stage.role === 'weights' || stage.role === 'adapter' || stage.role === 'vision') {
    return { noveltyScore: 2, isSignatureInnovation: false }
  }
  return { noveltyScore: 1, isSignatureInnovation: false }
}

export function directFlowTimeline(
  stages: FlowStage[],
  spec: ArchSpec,
  highlightBlockIds: string[] = [],
): DirectedFlowStage[] {
  const hl = new Set(highlightBlockIds)
  return stages.map(stage => {
    const tag = classifyNoveltyForStage(stage, spec, hl)
    return {
      ...stage,
      noveltyScore: tag.noveltyScore,
      isSignatureInnovation: tag.isSignatureInnovation,
      ...(tag.signatureLabel ? { signatureLabel: tag.signatureLabel } : {}),
    }
  })
}

export function buildDataProbe(
  spec: ArchSpec,
  stages: FlowStage[],
  _blockGraph?: BlockGraphIR,
): DataProbe {
  const identity = resolveProbeIdentity(spec, stages)
  const transitions: DataProbeTransition[] = []
  let prevShape = identity.initialShape
  for (const stage of stages) {
    const outShape = stage.tensorShape || prevShape
    transitions.push({
      stageId: stage.id,
      inShape: prevShape,
      outShape,
      summary: `${stage.title}: ${stage.subtitle || outShape}`,
    })
    prevShape = outShape
  }
  return {
    modality: identity.modality,
    sampleLabel: identity.sampleLabel,
    initialShape: identity.initialShape,
    transitions,
  }
}

export function directChoreography(input: {
  stages: FlowStage[]
  blockGraph: BlockGraphIR
  spec: ArchSpec
  highlightBlockIds?: string[]
}): DirectedChoreographyResult {
  const timeline = directFlowTimeline(input.stages, input.spec, input.highlightBlockIds ?? [])
  const baseSteps = deriveChoreographyForTimeline(timeline, input.blockGraph)
  const steps: ChoreographyStep[] = baseSteps.map((step, i) => {
    const st = timeline[i]
    const motion = st ? inferMotionPrimitive(st, null) : step.motion
    return {
      ...step,
      motion: step.motion || motion,
      noveltyScore: st?.noveltyScore,
      isSignatureInnovation: st?.isSignatureInnovation,
    }
  })
  const dataProbe = buildDataProbe(input.spec, timeline, input.blockGraph)
  return { timeline, steps, dataProbe }
}
