/**
 * Unified Dual-Source Model Evidence, Block Schedule IR & Compiled Scene Contracts
 * (`src/modular/evidence/types.ts`).
 *
 * Fuses SafeTensors physical headers (`weight_map` + Range-probed shapes/dtypes)
 * with `config.json` / `model_index.json` / `modules.json` runtime scalars so neither source is dropped.
 */
import type { FlowStage, FlowTimelineOptions, VisionPatchGrid } from '../../engine/semantic/flowSimulation'
import type { WalkthroughStep } from '../../engine/semantic/walkthroughSteps'
import type { StageNarration } from '../../visualization/diagram/scene3dNarration'
import type { DiagramLayout, DetailPreset, SemanticNode, WorkspaceState } from '../../engine/semantic/types'
import type { ArchSpec } from '../../engine/spec'
import type { CustomArchitectureSpec } from '../custom/types'
import type {
  ClassificationConfidence,
  DomainClassification,
  DomainFamilyId,
  PerLayerSchedule,
} from '../../engine/domains/types'
import type { InventoryResult } from '../../graph/tensors'
import type { TensorInfo } from '../../graph/types'
import type { AtlasLayout, AtlasOptions } from '../../visualization/diagram/atlas/core'
import type { ChoreographyStep } from '../choreography/types'
import type { DataProbe } from '../choreography/director'
import type { BlockGraphIR } from '../graph/types'

export type ProvenanceTag = 'verified_safetensors' | 'config_json' | 'inferred'

export type SafeTensorsSourceKind =
  | 'index_json'
  | 'single_header'
  | 'multi_component_index'
  | 'local'
  | 'declarative_classical'
  | 'none'

export interface TensorShapeMeta {
  invalidShape?: true
  shape: number[]
  dtype: string
}

export interface TensorEntry {
  key: string
  relativeKey: string
  shard: string
  shape?: number[]
  dtype?: string
  numel?: number | null
  layerIndex?: number
}

export interface BlockVariantCluster {
  variantId: number
  fingerprint: string
  layerIndices: number[]
  samplePrefix: string
  relativeKeys: string[]
  inferredLabel: string
}

export type BlockSchedulePattern =
  | 'uniform'
  | 'staged_warmup'
  | 'periodic_cycle'
  | 'multi_component'
  | 'declarative_classical'

export interface BlockScheduleIR {
  pattern: BlockSchedulePattern
  layerCount: number
  variantMap: number[]
  variants: BlockVariantCluster[]
  globalTensors: TensorEntry[]
  layerTensorsByIndex: Record<number, TensorEntry[]>
  allTensors: TensorEntry[]
  quantizedScaleKeys: string[]
  layerPrefixes: string[]
  cyclePeriod?: number
  densePrefixCount: number
}

export interface ShapeAlgebraMetrics {
  hiddenSize?: number
  hiddenProvenance?: ProvenanceTag
  vocabSize?: number
  vocabProvenance?: ProvenanceTag
  numLayers: number
  numLayersProvenance: ProvenanceTag
  numAttentionHeads?: number
  headsProvenance?: ProvenanceTag
  numKvHeads?: number
  kvHeadsProvenance?: ProvenanceTag
  headDim?: number
  headDimProvenance?: ProvenanceTag
  intermediateSize?: number
  intermediateProvenance?: ProvenanceTag
  moeIntermediateSize?: number
  sharedExpertIntermediateSize?: number
  routedExperts?: number
  sharedExperts?: number
  topK?: number
  topKProvenance?: ProvenanceTag
  qLoraRank?: number
  kvLoraRank?: number
  qkNopeHeadDim?: number
  qkRopeHeadDim?: number
  vHeadDim?: number
  qkvFused: boolean
  gateUpFused: boolean
  hasQkNorm: boolean
  hasAttnBias: boolean
  tiedEmbeddings: boolean
  isQuantizedFp8: boolean
  inferredAttentionKind?: 'MHA' | 'GQA' | 'MQA' | 'MLA'
  kvRatio?: string
  kvCacheSavingsPct?: number
  mlpGated?: boolean
  mlpExpansionRatio?: number
  inferredMla?: boolean
  mlaCompressionRatioPct?: number
  totalVerifiedParams: number | null
  estimatedParams: number | null
}

export interface ModelEvidence {
  repoId: string
  /** Repository revision used to load the weight map and its shard headers. */
  revision?: string
  rawConfig: Record<string, any> | null
  subConfigs: Record<string, Record<string, any>>
  modelIndex: Record<string, any> | null
  modulesJson: Array<Record<string, any>> | null
  adapterConfig: Record<string, any> | null
  repoMeta: {
    pipelineTag: string | null
    libraryName: string | null
    siblings?: string[]
  } | null
  safeTensorsSource: SafeTensorsSourceKind
  weightMap: Record<string, string>
  componentByShard?: Record<string, string>
  tensorMeta: Record<string, TensorShapeMeta>
  totalSizeBytes?: number
  probedShards: string[]
  componentOutcomes?: Record<string, 'loaded' | 'disabled' | 'failed'>
  failedComponents?: string[]
  disabledComponents?: string[]
  inventory: InventoryResult
  schedule: BlockScheduleIR
  algebra: ShapeAlgebraMetrics
}

export type DetectionCurationLevel = 'custom' | 'subfamily' | 'archetype' | 'structural'

export interface DetectionResult {
  level: DetectionCurationLevel
  archetypeId: string
  subfamilyId: string
  subfamilyTitle: string
  domainFamily: DomainFamilyId
  customShowcaseId?: string
  declarativeArchId?: string
  confidence: ClassificationConfidence
  classification: DomainClassification
  perLayerSchedule: PerLayerSchedule
  customSpec: CustomArchitectureSpec | null
  evidenceNotes: string[]
}

export type ExportRenderMode = 'workspace' | 'preset1' | 'preset2' | 'preset3'

export interface CompiledModelScene {
  modelId: string
  evidence: ModelEvidence
  detection: DetectionResult
  archSpec: ArchSpec
  blockGraph: BlockGraphIR
  tensors: TensorInfo[]
  curationLevel: DetectionCurationLevel
  buildSemanticTreeForLayer: (selectedLayer: number, selectedVisionLayer?: number) => SemanticNode
  computeLayout: (state: WorkspaceState) => DiagramLayout
  renderSvg: (state: WorkspaceState, interactive?: boolean) => string
  buildAtlas: (opts: AtlasOptions) => AtlasLayout
  buildFlowTimeline: (opts: FlowTimelineOptions) => FlowStage[]
  buildChoreography: (opts: FlowTimelineOptions) => ChoreographyStep[]
  dataProbe: DataProbe
  buildDataProbe: (opts?: Partial<FlowTimelineOptions>) => DataProbe
  getWalkthroughSteps: (preset: DetailPreset, selectedLayer: number, selectedVisionLayer: number) => WalkthroughStep[]
  narrateStage: (
    stage: FlowStage,
    ctx: { tokens: string[]; grid: VisionPatchGrid | null; layer: number; visionLayer: number; seqLen?: number }
  ) => StageNarration
  exportAll4Modes: (
    workspaceState?: Partial<WorkspaceState>
  ) => Record<ExportRenderMode, { layout: DiagramLayout; svg: string }>
}
