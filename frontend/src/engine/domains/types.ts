export type DomainFamilyId =
  | 'text'
  | 'vision'
  | 'video'
  | 'audio'
  | 'multimodal'
  | 'spatial_3d'
  | 'time_series'
  | 'graph'
  | 'tabular'
  | 'recommendation'
  | 'science_physics'
  | 'bio_omics'
  | 'robotics_control'
  | 'world_models'
  | 'geospatial'
  | 'medical'
  | 'biosignal'
  | 'classical_ml'

export type InspectionMode =
  | 'semantic_full'
  | 'semantic_partial'
  | 'structural_checkpoint_tree'
  | 'metadata_only'

export type SupportStage =
  | 'semantic_full'
  | 'semantic_partial'
  | 'structural_only'
  | 'planned'

export type ClassificationConfidence =
  | 'explicit'
  | 'manifest'
  | 'config_signature'
  | 'tensor_signature'
  | 'heuristic'

export type GenerativeParadigmId =
  | 'generative.autoregressive'
  | 'generative.gan'
  | 'generative.vae'
  | 'generative.vq_latent'
  | 'generative.diffusion_score'
  | 'generative.discrete_diffusion'
  | 'generative.flow_matching'
  | 'generative.normalizing_flow'
  | 'generative.energy_based'
  | 'generative.consistency'
  | 'generative.adversarial_distillation'
  | 'generative.latent_world_model'

export type TrainingObjectiveId =
  | 'objective.causal_next_token'
  | 'objective.masked_token_prediction'
  | 'objective.span_corruption'
  | 'objective.contrastive_alignment'
  | 'objective.masked_reconstruction'
  | 'objective.joint_embedding_prediction'
  | 'objective.self_distillation'
  | 'objective.reconstruction'
  | 'objective.metric_learning'
  | 'objective.preference_optimization'
  | 'objective.reinforcement_learning'
  | 'objective.imitation_learning'
  | 'objective.physics_residual'
  | 'objective.next_event_prediction'

export type TaskHeadId =
  | 'head.sequence_classification'
  | 'head.token_classification'
  | 'head.embedding_pooling'
  | 'head.cross_encoder_score'
  | 'head.object_detection'
  | 'head.instance_segmentation'
  | 'head.semantic_segmentation'
  | 'head.keypoint_pose'
  | 'head.depth_normal'
  | 'head.ocr_document'
  | 'head.asr_ctc'
  | 'head.asr_transducer'
  | 'head.tts_acoustic'
  | 'head.vocoder'
  | 'head.forecast_point'
  | 'head.forecast_distribution'
  | 'head.anomaly_score'
  | 'head.node_classification'
  | 'head.link_prediction'
  | 'head.graph_property'
  | 'head.molecular_coordinates'
  | 'head.action_sequence'
  | 'head.reward_value'
  | 'head.survival_hazard'

export interface DomainFamilyMeta {
  id: DomainFamilyId
  label: string
  shortLabel: string
  accent: string
  defaultInput: string
  defaultOutput: string
  isOptional: boolean
  description: string
}

export interface QuantizationConfigGroup {
  name: string
  scheme?: string
  numBits?: number | null
  groupSize?: number | null
  strategy?: string | null
  targets?: string[]
}

export interface QuantizationInfo {
  method: string
  bits?: number | null
  groupSize?: number | null
  subType?: string | null
  doubleQuant?: boolean | null
  descAct?: boolean | null
  sym?: boolean | null
  weightBlockSize?: [number, number] | null
  configGroups?: QuantizationConfigGroup[]
  effectiveBitsPerWeight?: number | null
  totalWeightBytes?: number | null
  auxBytes?: number | null
  unquantizedLayers?: string[]
  detectedFrom?: 'config' | 'tensors' | 'config+tensors'
}

export interface PerLayerSchedule {
  layerTypes: string[] | null
  mlpLayerTypes: string[] | null
  headsPerLayer: number[] | null
  kvHeadsPerLayer: number[] | null
  mtpLayerTypes: string[] | null
  hasHeterogeneousSchedule: boolean
}

export interface DomainClassification {
  domainFamily: DomainFamilyId
  domainLabel: string
  subfamilyId: string
  subfamilyLabel: string
  archPluginId: string | null
  inspectionMode: InspectionMode
  supportStage: SupportStage
  confidence: ClassificationConfidence
  evidence: string[]
  generativeParadigms: GenerativeParadigmId[]
  trainingObjectives: TrainingObjectiveId[]
  taskHeads: TaskHeadId[]
  libraryName?: string | null
  quantization?: QuantizationInfo | null
  requiresTrustRemoteCode?: boolean
  isCompositeWrapper?: boolean
  collapsedSubConfigs?: string[]
  compatibilityAliases?: string[]
}

export type TopologyStageOpKind =
  | 'io'
  | 'embed'
  | 'conv'
  | 'attention'
  | 'cross_attention'
  | 'ssm'
  | 'rnn'
  | 'mlp'
  | 'moe'
  | 'graph_mp'
  | 'spectral'
  | 'latent'
  | 'sampler'
  | 'renderer'
  | 'memory'
  | 'projector'
  | 'pool'
  | 'head'
  | 'spatial'
  | 'field'
  | 'tabular'
  | 'tree'
  | 'action'
  | 'world'

export type PreviewMatrixKind =
  | 'causal'
  | 'sliding_window'
  | 'bidirectional'
  | 'windowed_vision'
  | 'prefix_bidirectional'
  | 'cross_attention'
  | 'norm'
  | 'ffn'
  | 'embed'
  | 'head'
  | 'moe'

export type ComponentKind =
  | 'token_embed'
  | 'clip_text_encoder'
  | 'timestep_schedule'
  | 'vae_encoder'
  | 'vae_decoder'
  | 'unet_down'
  | 'unet_bottleneck'
  | 'unet_up'
  | 'dit_block'
  | 'conv_pyramid'
  | 'ssm_scan'
  | 'linear_rnn'
  | 'attention_block'
  | 'cross_attention'
  | 'moe_router'
  | 'audio_frontend'
  | 'rvq_codebook'
  | 'vocoder_synth'
  | 'graph_mp'
  | 'tabular_tree'
  | 'tabular_attn'
  | 'world_dynamics'
  | 'action_policy'
  | 'spatial_3d'
  | 'scientific_field'
  | 'task_head'

export type StepVisualKind =
  | 'tokens'
  | 'embed'
  | 'patchify'
  | 'norm'
  | 'qkv'
  | 'rope'
  | 'softmax'
  | 'swiglu'
  | 'moe'
  | 'merger'
  | 'residual'
  | 'logits'
  | 'vae_reparam'
  | 'vae_spatial'
  | 'unet_skip'
  | 'denoising_loop'
  | 'adaln_mod'
  | 'conv_scan'
  | 'ssm_scan'
  | 'waveform_spec'
  | 'rvq_codebook'
  | 'graph_mp'
  | 'tree_ensemble'
  | 'world_rollout'
  | 'spatial_3d'
  | 'layer_stack'

export interface SubStepTemplate {
  id: string
  label: string
  badge: string
  formula: string
  shapeExpr?: string
  summary: string
  body?: string[]
  analogy?: string
  visualKind?: StepVisualKind
  previewKind?: PreviewMatrixKind
  tensorPatterns?: string[]
  layerRange?: [number, number]
  layerWords?: [string, string]
}

export interface RichFlowStepMeta {
  chapter: string
  headline: string
  body: string[]
  legend: Array<{ role: 'io' | 'weight' | 'act' | 'agg' | 'vision' | 'adapter'; text: string }>
  analogy?: string
  visualKind?: StepVisualKind
  componentKind?: ComponentKind
  layerWords?: [string, string]
  repeatCount?: number
  tensorPatterns?: string[]
  flopsEstimate?: number | null
}

export interface TopologyStageTemplate {
  id: string
  label: string
  badge: string
  opKind: TopologyStageOpKind
  componentKind?: ComponentKind
  visualKind?: StepVisualKind
  column?: 'left' | 'center' | 'right'
  repeatCountKey?: string
  defaultRepeatCount?: number
  dimExpr?: string
  shapeExpr: string
  formula: string
  summary: string
  subModules: string[]
  innerBlocks?: Array<{
    idSuffix: string
    label: string
    sublabel?: string
    kind: string
    expandable?: boolean
  }>
  subSteps?: SubStepTemplate[]
  tensorPatterns?: string[]
  previewKind?: PreviewMatrixKind
  edgesFrom?: string[]
  edgeLabel?: string
  isDashedEdge?: boolean
}

export type SubfamilyStatus =
  | 'verified_native'
  | 'verified_template'
  | 'declarative_preview'
  | 'supported'
  | 'partial'
  | 'planned'
  | 'optional'

export interface SubfamilyCatalogEntry {
  id: string
  domainFamily: DomainFamilyId
  title: string
  priority: 'P1' | 'P2' | 'P3' | 'P4' | 'P5' | 'P6'
  status: SubfamilyStatus
  usesNativeTransformerRenderer?: boolean
  paramFormula?: string
  compatibilityAliases?: string[]
  generativeParadigms?: GenerativeParadigmId[]
  trainingObjectives?: TrainingObjectiveId[]
  taskHeads?: TaskHeadId[]
  modelTypes?: string[]
  architectures?: string[]
  diffusersClasses?: string[]
  libraryNames?: string[]
  configKeys?: string[]
  tensorPatterns?: string[]
  pipelineTags?: string[]
  repoKeywords?: string[]
  stages?: TopologyStageTemplate[]
}

export interface ConcreteTopologyNode {
  id: string
  label: string
  badge: string
  opKind: TopologyStageOpKind
  componentKind?: ComponentKind
  visualKind?: StepVisualKind
  column: 'left' | 'center' | 'right'
  repeatCount: number
  shapeStr: string
  dimSummary: string
  formula: string
  summary: string
  subModules: string[]
  innerBlocks?: Array<{
    idSuffix: string
    label: string
    sublabel?: string
    kind: string
    expandable?: boolean
  }>
  subSteps?: SubStepTemplate[]
  tensorPatterns: string[]
  previewKind: PreviewMatrixKind
  params: number | null
  verifiedParams: number | null
  paramSource: 'safetensors' | 'config_estimate' | 'partial' | 'unknown'
}

export interface ConcreteTopologyEdge {
  from: string
  to: string
  label?: string
  dashed?: boolean
}

export interface SubfamilyEngineIR {
  domainFamily: DomainFamilyId
  domainLabel: string
  subfamilyId: string
  subfamilyTitle: string
  inputLabel: string
  outputLabel: string
  nodes: ConcreteTopologyNode[]
  edges: ConcreteTopologyEdge[]
  customLeftCallouts?: Array<{ title: string; detail: string }>
  customRightCallouts?: Array<{ title: string; detail: string }>
}

export interface DomainCatalogFile {
  version: number
  families: DomainFamilyMeta[]
  subfamilies: SubfamilyCatalogEntry[]
}
