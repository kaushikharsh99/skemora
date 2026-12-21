/**
 * Reusable Tier-1 Domain Family representation component.
 * Renders the canonical architectural motif diagram, tensor I/O contract, and shared math invariants
 * for each of the 18 Level-1 Domain Families using the project's soft matte visual theme (zero gradients).
 */
import React from 'react'
import type { DomainFamilyId } from '../../engine/domains/types'
import { getDomainFamilyMeta } from '../../engine/domains'

export interface FamilyRepresentationProps {
  family: DomainFamilyId
  activeSubfamilyId?: string | null
  compact?: boolean
}

interface FamilyVisualProfile {
  accent: string
  tint: string
  border: string
  ioContract: string
  spatialGeometry: string
  keyInvariants: string[]
  motifKind:
    | 'sequence'
    | 'pyramid'
    | 'temporal'
    | 'spectrogram'
    | 'bridge'
    | 'triplane'
    | 'horizon'
    | 'message_ring'
    | 'row_col'
    | 'two_tower'
    | 'spectral'
    | 'pairformer'
    | 'vla_action'
    | 'rollout_loop'
    | 'multiband'
    | 'volume_slice'
    | 'multilead'
    | 'split_tree'
}

export const FAMILY_PROFILES: Record<DomainFamilyId, FamilyVisualProfile> = {
  text: {
    accent: '#3d6338',
    tint: '#e4ede1',
    border: '#c2d3bc',
    ioContract: '[B, T] token IDs -> [B, T, V] logits / [B, T, D] embeddings',
    spatialGeometry: 'Residual Spine + Pre-Norm + Masked/Linear Mixer + FFN/MoE',
    keyInvariants: ['1D token stream', 'Causal / bidirectional / SSM mask', 'Residual stream addition'],
    motifKind: 'sequence',
  },
  vision: {
    accent: '#5c6a8e',
    tint: '#e5e9f2',
    border: '#c5cce0',
    ioContract: '[B, C, H, W] image -> [B, K] / masks / [B, C, H, W] pixels',
    spatialGeometry: 'Hierarchical Spatial Pyramid + Multi-Scale Skips / Patch Grid',
    keyInvariants: ['2D patch or conv receptive field', 'Multi-scale H/4..H/32 downsampling', 'Spatial translation/window inductive bias'],
    motifKind: 'pyramid',
  },
  video: {
    accent: '#4e5b7d',
    tint: '#e5e9f2',
    border: '#c5cce0',
    ioContract: '[B, C, T, H, W] frames -> [B, C, T, H, W] clip / tracks',
    spatialGeometry: '3D Causal Tubelet Stack + Factorized/Joint Space-Time Attention',
    keyInvariants: ['3D RoPE / spatiotemporal tubelets', 'Causal temporal VAE compression', 'Cross-frame temporal consistency'],
    motifKind: 'temporal',
  },
  audio: {
    accent: '#3b8c7a',
    tint: '#e0f0ec',
    border: '#b8d9d0',
    ioContract: '[B, T_wav] / [B, M_mel, T] -> text / RVQ codes / waveform',
    spatialGeometry: 'Mel/Sinc Filterbank -> Conformer / AR+Depth Codec -> Neural Vocoder',
    keyInvariants: ['Sub-sampled acoustic frame rate', 'Multi-codebook RVQ/FSQ levels', 'Phase-consistent iSTFT/vocoding'],
    motifKind: 'spectrogram',
  },
  multimodal: {
    accent: '#b36b58',
    tint: '#f4e6e2',
    border: '#dfc2ba',
    ioContract: '(Image / Audio / Video + Text) -> Shared Embedding / Multimodal Output',
    spatialGeometry: 'Modality Towers + Spatial/Q-Former Bridge + Unified Backbone',
    keyInvariants: ['Per-modality specialized encoders', 'Dimension & token-count projection', 'Cross-modal attention alignment'],
    motifKind: 'bridge',
  },
  spatial_3d: {
    accent: '#496e7d',
    tint: '#e4ecef',
    border: '#c1d1d6',
    ioContract: 'Multi-View / Point / Pose -> Triplane / 3DGS / Mesh / SDF',
    spatialGeometry: 'Camera Frustum / Point Set -> Orthogonal Triplane (XY/XZ/YZ) -> 3D Render',
    keyInvariants: ['SE(3) / camera extrinsic geometry', 'Sparse 3D voxel / triplane / splat primitives', 'Differentiable volumetric/raster rendering'],
    motifKind: 'triplane',
  },
  time_series: {
    accent: '#327668',
    tint: '#e0f0ec',
    border: '#b8d9d0',
    ioContract: '[B, C, L_ctx] + covariates -> [B, C, H_horizon, Q_quantiles]',
    spatialGeometry: 'Temporal Patch / Series Decomposition -> Masked Horizon Quantile Fan',
    keyInvariants: ['Strict past-only causal window', 'RevIN instance normalization', 'Multi-quantile probabilistic head'],
    motifKind: 'horizon',
  },
  graph: {
    accent: '#3f6e44',
    tint: '#e4ede1',
    border: '#c2d3bc',
    ioContract: 'G = (V, E, X_v, E_uv) -> node / edge / graph readouts',
    spatialGeometry: 'k-Hop Neighborhood Message Aggregation + Edge/Global Structural Bias',
    keyInvariants: ['Permutation equivariance on unordered sets', 'Local edge-to-node aggregation', 'Readout pooling across graph'],
    motifKind: 'message_ring',
  },
  tabular: {
    accent: '#b8832c',
    tint: '#f6edd9',
    border: '#e5d1a3',
    ioContract: 'Heterogeneous [N_rows, F_num + F_cat] -> class logits / values',
    spatialGeometry: 'Per-Column Tokenizer -> Alternating Feature/Row Cross-Sample Attention',
    keyInvariants: ['Column-wise heterogeneous tokenization', 'In-context row/sample attention (PFN)', 'Invariant to column permutation'],
    motifKind: 'row_col',
  },
  recommendation: {
    accent: '#a15d4c',
    tint: '#f4e6e2',
    border: '#dfc2ba',
    ioContract: '(User History + Context, Candidate Item) -> Top-K Score / CTR',
    spatialGeometry: 'Symmetric User & Item Embedding Towers -> Cross/DIN Attention + MMoE',
    keyInvariants: ['High-cardinality sparse ID embedding tables', 'Bounded-degree feature crossing (DCN)', 'ANN dot-product retrieval + multi-task ranking'],
    motifKind: 'two_tower',
  },
  science_physics: {
    accent: '#5c6a8e',
    tint: '#e5e9f2',
    border: '#c5cce0',
    ioContract: 'Mesh / PDE Initial Field u(x, t0) -> Rollout u(x, t0 + dt) / Forces',
    spatialGeometry: 'Spectral FFT Modes / Mesh Encoder-Processor-Decoder -> Physics Rollout',
    keyInvariants: ['Resolution-invariant Fourier / GNO operator', 'Physical symmetry & conservation constraints', 'Autoregressive stability'],
    motifKind: 'spectral',
  },
  bio_omics: {
    accent: '#3b8c7a',
    tint: '#e0f0ec',
    border: '#b8d9d0',
    ioContract: 'AA / DNA / Molecule Graph -> Embeddings / 3D All-Atom Coordinates',
    spatialGeometry: '1D Sequence Track + 2D Pairwise Residue Matrix -> SE(3) Folding Trunk',
    keyInvariants: ['MSA / single-sequence evolutionary representation', 'Triangle multiplicative pair updates', 'SE(3)-equivariant all-atom frame placement'],
    motifKind: 'pairformer',
  },
  robotics_control: {
    accent: '#b36b58',
    tint: '#f4e6e2',
    border: '#dfc2ba',
    ioContract: '(RGB Views + Instruction + Proprioception) -> Action Chunk [H, D_act]',
    spatialGeometry: 'VLM Backbone + Flow-Matching / Diffusion Action Chunking Expert',
    keyInvariants: ['Multi-step temporal action chunking', 'Closed-loop proprioceptive state conditioning', 'Continuous or tokenized motor outputs'],
    motifKind: 'vla_action',
  },
  world_models: {
    accent: '#536080',
    tint: '#e5e9f2',
    border: '#c5cce0',
    ioContract: '(Obs_t, Action_t) -> Predicted Latent z_{t+1} / Rollout Frames',
    spatialGeometry: 'Context Encoder + Action-Conditioned Latent Dynamics Loop + Predictor',
    keyInvariants: ['Latent state prediction vs pixel reconstruction', 'Action-conditioned transition operator', 'Imagined rollout horizon'],
    motifKind: 'rollout_loop',
  },
  geospatial: {
    accent: '#2d4a1d',
    tint: '#e4e8d4',
    border: '#c2ccaa',
    ioContract: '[B, Bands, T_dates, H, W] + (lat/lon, GSD) -> Flood / Crop / Change Map',
    spatialGeometry: 'Dynamic Wavelength Patch Embed + Temporal-Spatial Attention -> Geo Head',
    keyInvariants: ['Physical ground sample distance (GSD) scaling', 'Wavelength-conditioned band encoding', 'Bi-temporal Siamese change differencing'],
    motifKind: 'multiband',
  },
  medical: {
    accent: '#9e5245',
    tint: '#f4e6e2',
    border: '#dfc2ba',
    ioContract: '3D CT/MRI Volume / WSI / EHR -> Segmentation Mask / Clinical Risk',
    spatialGeometry: 'Anisotropic 3D Volumetric U-Net / Gigapixel WSI MIL Pyramid',
    keyInvariants: ['Anisotropic z-spacing voxel kernels', 'Skip connections for sub-millimeter boundaries', 'Longitudinal / clinical censoring support'],
    motifKind: 'volume_slice',
  },
  biosignal: {
    accent: '#a6604e',
    tint: '#f4e6e2',
    border: '#dfc2ba',
    ioContract: '[B, Leads_C, T_samples] (EEG / ECG / EMG) -> Sleep / Arrhythmia / BCI',
    spatialGeometry: 'Spatial Lead Filter + Temporal Sinc/Conformer + Epoch Sequence Model',
    keyInvariants: ['Electrode montage topology awareness', 'Physiological frequency bands (delta-gamma)', 'Artifact-resilient channel attention'],
    motifKind: 'multilead',
  },
  classical_ml: {
    accent: '#636d57',
    tint: '#f0efe7',
    border: '#d3d3c3',
    ioContract: 'Tabulated Feature Matrix [N, F] -> Leaf Score / Kernel / Posterior',
    spatialGeometry: 'Additive Tree Splits / Kernel Support Vectors / Probabilistic Factor Graph',
    keyInvariants: ['Deterministic non-deep decision boundaries', 'Second-order Newton gradient boosting', 'Exact uncertainty / margin bounds'],
    motifKind: 'split_tree',
  },
}

function renderMotifBoxes(profile: FamilyVisualProfile): React.ReactNode {
  const { accent, tint, border, motifKind } = profile
  const boxFill = '#ffffff'
  switch (motifKind) {
    case 'pyramid':
    case 'volume_slice':
      return (
        <g>
          {[0, 1, 2, 3].map(idx => {
            const w = 48 - idx * 8
            const x = 18 + idx * 62
            return (
              <g key={idx}>
                <rect x={x} y={14 + idx * 3} width={w} height={42 - idx * 6} rx={5} fill={idx === 3 ? tint : boxFill} stroke={accent} strokeWidth={1.4} />
                <text x={x + w / 2} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>
                  {motifKind === 'volume_slice' ? `Z/${1 << idx}` : `H/${1 << idx}`}
                </text>
                {idx < 3 && <line x1={x + w + 2} y1={35} x2={x + 60} y2={35} stroke={accent} strokeWidth={1.2} />}
              </g>
            )
          })}
        </g>
      )
    case 'triplane':
      return (
        <g>
          {['Plane XY', 'Plane XZ', 'Plane YZ'].map((lbl, idx) => (
            <g key={lbl}>
              <rect x={22 + idx * 72} y={16} width={60} height={36} rx={5} fill={idx === 1 ? tint : boxFill} stroke={accent} strokeWidth={1.4} />
              <text x={52 + idx * 72} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>{lbl}</text>
            </g>
          ))}
          <rect x={244} y={16} width={58} height={36} rx={5} fill={tint} stroke={accent} strokeWidth={1.6} />
          <text x={273} y={38} textAnchor="middle" fontSize={8.5} fontWeight={800} fill={accent}>3D Render</text>
        </g>
      )
    case 'bridge':
    case 'two_tower':
      return (
        <g>
          <rect x={16} y={10} width={78} height={22} rx={5} fill={boxFill} stroke={accent} strokeWidth={1.4} />
          <text x={55} y={24} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>
            {motifKind === 'two_tower' ? 'User Tower' : 'Vision / Audio'}
          </text>
          <rect x={16} y={38} width={78} height={22} rx={5} fill={boxFill} stroke={accent} strokeWidth={1.4} />
          <text x={55} y={52} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>
            {motifKind === 'two_tower' ? 'Item Tower' : 'Text / Prompt'}
          </text>
          <line x1={96} y1={21} x2={128} y2={34} stroke={accent} strokeWidth={1.4} />
          <line x1={96} y1={49} x2={128} y2={36} stroke={accent} strokeWidth={1.4} />
          <rect x={130} y={16} width={86} height={38} rx={6} fill={tint} stroke={accent} strokeWidth={1.6} />
          <text x={173} y={38} textAnchor="middle" fontSize={8.5} fontWeight={800} fill={accent}>
            {motifKind === 'two_tower' ? 'Dot / Cross' : 'Fusion Bridge'}
          </text>
          <line x1={218} y1={35} x2={236} y2={35} stroke={accent} strokeWidth={1.4} />
          <rect x={238} y={18} width={64} height={34} rx={5} fill={boxFill} stroke={border} strokeWidth={1.5} />
          <text x={270} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>Output Head</text>
        </g>
      )
    case 'rollout_loop':
    case 'vla_action':
      return (
        <g>
          <rect x={16} y={16} width={68} height={36} rx={5} fill={boxFill} stroke={accent} strokeWidth={1.4} />
          <text x={50} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>Obs / State</text>
          <line x1={86} y1={34} x2={106} y2={34} stroke={accent} strokeWidth={1.4} />
          <rect x={108} y={16} width={84} height={36} rx={5} fill={tint} stroke={accent} strokeWidth={1.6} />
          <text x={150} y={38} textAnchor="middle" fontSize={8.5} fontWeight={800} fill={accent}>
            {motifKind === 'vla_action' ? 'Flow / VLA' : 'Dynamics z_t'}
          </text>
          <line x1={194} y1={34} x2={214} y2={34} stroke={accent} strokeWidth={1.4} />
          <rect x={216} y={16} width={84} height={36} rx={5} fill={boxFill} stroke={accent} strokeWidth={1.4} />
          <text x={258} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>
            {motifKind === 'vla_action' ? 'Chunk [H, A]' : 'Rollout z_{t+1}'}
          </text>
          <path d="M 258 53 L 258 63 L 150 63 L 150 53" fill="none" stroke={accent} strokeWidth={1.2} strokeDasharray="3 2" />
        </g>
      )
    default: {
      const labels: Record<string, [string, string, string, string]> = {
        sequence: ['Tokens', 'Mixer / Attn', 'FFN / MoE', 'Logits'],
        temporal: ['Frames T', 'Tubelets', '3D RoPE', 'Clip'],
        spectrogram: ['Mel / Wav', 'Conformer', 'RVQ / Flow', 'Vocoder'],
        horizon: ['Ctx [L]', 'Patch/Decomp', 'Causal Attn', 'q10/50/90'],
        message_ring: ['Nodes V', 'Edge Msg', 'Neighbor Agg', 'Graph Pool'],
        row_col: ['Columns', 'Col Attn', 'Row PFN', 'Targets'],
        spectral: ['Field u(x)', 'FFT Modes', 'Spectral', 'PDE u(t+1)'],
        pairformer: ['1D Seq', '2D Pair [L,L]', 'Triangle', 'SE(3) Fold'],
        multiband: ['Bands/SAR', 'GSD Patch', 'Space-Time', 'Geo Mask'],
        multilead: ['12-Lead', 'Spatial Ch', 'Bandpass', 'Clinical'],
        split_tree: ['Features', 'Split <= tau', 'Boost Tree', 'Margin'],
      }
      const cols = labels[motifKind] ?? labels.sequence
      return (
        <g>
          {cols.map((lbl, idx) => (
            <g key={lbl}>
              <rect
                x={14 + idx * 74}
                y={16}
                width={62}
                height={36}
                rx={5}
                fill={idx === 1 || idx === 2 ? tint : boxFill}
                stroke={accent}
                strokeWidth={idx === 1 ? 1.7 : 1.3}
              />
              <text x={45 + idx * 74} y={38} textAnchor="middle" fontSize={8.5} fontWeight={700} fill={accent}>
                {lbl}
              </text>
              {idx < 3 && <line x1={77 + idx * 74} y1={34} x2={87 + idx * 74} y2={34} stroke={accent} strokeWidth={1.3} />}
            </g>
          ))}
        </g>
      )
    }
  }
}

export const FamilyRepresentation: React.FC<FamilyRepresentationProps> = ({
  family,
  activeSubfamilyId,
  compact = false,
}) => {
  const meta = getDomainFamilyMeta(family)
  const profile = FAMILY_PROFILES[family] ?? FAMILY_PROFILES.text

  return (
    <section
      className="family-rep-card"
      style={{
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
        borderLeft: `3.5px solid ${profile.accent}`,
        borderRadius: 8,
        padding: compact ? '8px 10px' : '10px 12px',
        marginTop: 8,
      }}
      aria-label={`Domain Family: ${meta.label}`}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, marginBottom: 4 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--ui-primary-ink)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          Tier 1 · Domain Family
        </span>
        <span style={{ fontSize: 10.5, fontFamily: 'ui-monospace, Menlo, monospace', color: 'var(--text-subtle)' }}>
          {family}
        </span>
      </div>

      <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--text-main)', marginBottom: 2 }}>
        {meta.label}
      </div>
      <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6 }}>
        {profile.spatialGeometry}
      </div>

      <svg
        viewBox="0 0 314 70"
        style={{ width: '100%', height: compact ? 52 : 66, background: `light-dark(${profile.tint}, #1b2218)`, borderRadius: 6, border: '1px solid var(--border-subtle)' }}
        role="img"
        aria-label={`${meta.shortLabel} canonical architecture flow`}
      >
        {renderMotifBoxes(profile)}
      </svg>

      {!compact && (
        <div style={{ marginTop: 6, fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.4 }}>
          <div>
            <strong>I/O Contract:</strong> <code>{profile.ioContract}</code>
          </div>
          <ul style={{ margin: '4px 0 0 16px', padding: 0 }}>
            {profile.keyInvariants.map(inv => (
              <li key={inv}>{inv}</li>
            ))}
          </ul>
          {activeSubfamilyId && (
            <div style={{ marginTop: 4, fontSize: 10.5, color: 'var(--text-subtle)' }}>
              Active subfamily specialization: <code>{activeSubfamilyId}</code>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
