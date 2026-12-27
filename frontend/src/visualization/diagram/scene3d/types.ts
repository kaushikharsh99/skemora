import type * as THREE from 'three'
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ArchSpec } from '../../../engine/spec'
import type { DetailPreset, DiagramLayout } from '../../../engine/semantic/types'
import type { FlowStage, FlowToken, VisionPatchGrid } from '../../../engine/semantic/flowSimulation'
import type {
  AnimatorBlockHandle,
  AtlasArrow,
  AtlasBlock,
  AtlasConduit,
  AtlasHeadScope,
  AtlasLayout,
  AtlasOptions,
  AtlasRole,
  AtlasStream,
  AtlasText,
  HeadIsolationState,
  ResourceRegistry,
} from '../scene3dModels'
import type { StageNarration } from '../scene3dNarration'
import type { SceneToolState } from './sceneTools'

export type { FlowStage, FlowToken, VisionPatchGrid }

export const GUIDE_W = 360

export interface TourClockState {
  lastStageKey: string
  stageT0Ms: number
  pausedFrac: number
  wasPlaying: boolean
  lastDurSec?: number
}

/**
 * Advances or freezes the 3D tour playback phase across step transitions and Play/Pause toggles.
 */
export function stepTourClock(
  clock: TourClockState,
  stageKey: string,
  isPlaying: boolean,
  nowMs: number,
  playDurSec: number,
): { s: number; stepChanged: boolean } {
  const durSec = Math.max(0.1, playDurSec)
  const stepChanged = stageKey !== clock.lastStageKey
  if (stepChanged) {
    clock.lastStageKey = stageKey
    clock.stageT0Ms = nowMs
    clock.pausedFrac = isPlaying ? 0 : 0.35
  } else if (clock.wasPlaying !== isPlaying) {
    if (isPlaying) {
      clock.stageT0Ms = nowMs - Math.min(0.95, clock.pausedFrac) * durSec * 1000
    } else {
      clock.pausedFrac = Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / durSec))
    }
  } else if (isPlaying && clock.lastDurSec && Math.abs(clock.lastDurSec - durSec) > 1e-4) {
    const frac = Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / clock.lastDurSec))
    clock.stageT0Ms = nowMs - frac * durSec * 1000
  }
  clock.wasPlaying = isPlaying
  clock.lastDurSec = durSec

  const s = isPlaying
    ? Math.min(0.9999, Math.max(0, (nowMs - clock.stageT0Ms) / 1000 / durSec))
    : clock.pausedFrac
  return { s, stepChanged }
}

export interface Scene3DCanvasProps {
  layout: DiagramLayout
  spec: ArchSpec
  preset: DetailPreset
  selectedLayer: number
  selectedVisionLayer?: number
  selectedNodeId: string | null
  onSelectNode: (id: string | null) => void
  flowTimeline: FlowStage[]
  flowTokens: FlowToken[]
  visionGrid?: VisionPatchGrid | null
  activeStageIndex: number
  isPlaying: boolean
  followCamera: boolean
  playbackSpeed: number
  resetTrigger?: number
  focusTrigger?: number
  onRegisterCapturePng?: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterExportGlb?: (fn: (() => Promise<Blob | null>) | null) => void
  onRegisterRecordWebM?: (fn: ((durationMs?: number) => Promise<Blob | null>) | null) => void
  /** 'explore' = full-model viewer (no playback UI); 'tour' = guided step-by-step walkthrough. */
  mode?: 'explore' | 'tour'
  depth?: AtlasOptions['depth']
  onDepthChange?: (depth: NonNullable<AtlasOptions['depth']>) => void
  /** Optional VLM tower filter in explore mode ('all' | 'vision' | 'projector' | 'text'). */
  stageFilter?: 'all' | 'vision' | 'projector' | 'text'
  /** Shown as a "Watch Live Explanation" button in explore mode when provided. */
  onStartTour?: () => void
  /** When true, skips WebGL rendering while keeping the scene and camera alive (e.g. covered by a modal). */
  paused?: boolean
  /** Optional CompiledModelScene builder hooks ensuring unified 3D Atlas + narration. */
  buildAtlasOverride?: (opts: AtlasOptions) => AtlasLayout
  narrateStageOverride?: (
    stage: FlowStage,
    ctx: { tokens: string[]; grid: VisionPatchGrid | null; layer: number; visionLayer: number; seqLen?: number }
  ) => StageNarration
}

export interface HoverInfo {
  name: string
  role: AtlasRole
  shape: string
  desc: string
  cell: string | null
  headMeta?: string | null
  x: number
  y: number
}

export interface BlockRuntime {
  blk: AtlasBlock
  mesh: THREE.Mesh
  mat: THREE.ShaderMaterial | null
  basic: THREE.MeshBasicMaterial[]
  label: THREE.Mesh | null
  labelBaseY: number
  basePos: THREE.Vector3
  labelMat: THREE.MeshBasicMaterial | null
  halo: THREE.Mesh | null
  dims: THREE.Group | null
  hl: number
  dim: number
}

export interface Thread {
  line: THREE.Mesh
  dot: THREE.Mesh
  dots: THREE.Mesh[]
  a: THREE.Vector3
  b: THREE.Vector3
  on: boolean
}

export interface Content {
  lightMap: THREE.WebGLRenderTarget
  atlas: AtlasLayout
  reg: ResourceRegistry
  root: THREE.Group
  blocks: Map<string, BlockRuntime>
  handles: Map<string, AnimatorBlockHandle>
  pickables: THREE.Object3D[]
  arrows: Array<{ a: AtlasArrow; mat: THREE.MeshBasicMaterial; op: number }>
  conduits: Array<{ c: AtlasConduit; mat: THREE.MeshBasicMaterial; op: number }>
  texts: Array<{ t: AtlasText; mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }>
  streams: Array<{ s: AtlasStream; mat: THREE.MeshBasicMaterial; op: number }>
  threads: Thread[]
  tileCursor: THREE.Mesh | null
  sections: Array<{ label: THREE.Group; mats: THREE.MeshBasicMaterial[]; lineMat: THREE.LineBasicMaterial; h: number }>
}

export interface CamGoal {
  target: THREE.Vector3
  dir: THREE.Vector3
  dist: number
}

export interface Engine {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  content: Content | null
  width: number
  height: number
  panelPx: number
  guideWanted: boolean
  goal: CamGoal | null
  hover: { id: string; u: number; v: number } | null
  userOverrideUntil: number
}

export interface LiveSceneState {
  spec: ArchSpec
  preset: DetailPreset
  activeStage: FlowStage | null
  stageIdx: number
  isPlaying: boolean
  playbackSpeed: number
  followCamera: boolean
  selectedNodeId: string | null
  flowTimeline: FlowStage[]
  tokens: Array<{ text: string; tokenId: number }>
  mode: 'explore' | 'tour'
  stageFilter: 'all' | 'vision' | 'projector' | 'text'
  activeHeadScope: AtlasHeadScope | null
  isolation: HeadIsolationState
  paused: boolean
  tools: SceneToolState
  kbFocusBlockId: string | null
  themeDark: boolean
}
