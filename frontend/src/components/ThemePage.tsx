import { useState } from 'react'
import { useTheme } from '../theme'
import { ArrowLeftIcon, CheckIcon, CopyIcon } from '../shared/ui/Icons'

interface TensorRoleSpec {
  id: 'weight' | 'act' | 'agg' | 'vision' | 'adapter' | 'io'
  name: string
  role: string
  baseHex: string
  deepHex: string
  lightTint: string
  darkTint: string
  cssVar: string
  usage: string
}

const TENSOR_ROLES: TensorRoleSpec[] = [
  {
    id: 'weight',
    name: 'Weights (learned)',
    role: 'Primary structure, projections, linear layers, LLM cards',
    baseHex: '#527bee',
    deepHex: '#2646a4',
    lightTint: '#e3e8ff',
    darkTint: '#162247',
    cssVar: '--tensor-weight',
    usage: 'Q/K/V/O matrices, dense MLP weights, active focus outline',
  },
  {
    id: 'act',
    name: 'Activations (per token)',
    role: 'Live state, verified badges, running flow',
    baseHex: '#23bf98',
    deepHex: '#067660',
    lightTint: '#e2fbef',
    darkTint: '#0d2f29',
    cssVar: '--tensor-act',
    usage: 'Per-token tensors, SafeTensors Verified badges, activation streams',
  },
  {
    id: 'agg',
    name: 'Norm / Softmax',
    role: 'Normalization, attention routing, MoE gates, warnings',
    baseHex: '#ffb447',
    deepHex: '#bf6a13',
    lightTint: '#fff3da',
    darkTint: '#33240e',
    cssVar: '--tensor-agg',
    usage: 'RMSNorm, Softmax, Partial Shards, MoE routing pills',
  },
  {
    id: 'vision',
    name: 'Vision input',
    role: 'Patch embeddings, ViT blocks, spatial towers',
    baseHex: '#9d78df',
    deepHex: '#7a55c2',
    lightTint: '#f1eaff',
    darkTint: '#241a3d',
    cssVar: '--tensor-vision',
    usage: 'Pure Vision modality chips, Conv2d/3d patchify stages',
  },
  {
    id: 'adapter',
    name: 'Projector / Connector',
    role: 'Cross-modal bridges, spatial mergers, VLM badges',
    baseHex: '#e36ea3',
    deepHex: '#c24a84',
    lightTint: '#ffe6f2',
    darkTint: '#381728',
    cssVar: '--tensor-adapter',
    usage: 'VLM modality chips, AvgPool/MLP connectors, token fusion',
  },
  {
    id: 'io',
    name: 'Tokens / IO',
    role: 'Neutral drafting chrome, input/output boundaries',
    baseHex: '#a3b0c2',
    deepHex: '#748297',
    lightTint: '#eef2f7',
    darkTint: '#1b2638',
    cssVar: '--tensor-io',
    usage: 'Secondary labels, token streams, neutral structural cards',
  },
]

const SURFACES = [
  { name: 'App Canvas', cssVar: '--bg-app', note: 'Drafting paper (#f5f7fb) / Blueprint night (#0b1120)' },
  { name: 'Surface', cssVar: '--bg-surface', note: 'Cards, inspector panels, nav chrome' },
  { name: 'Subtle Surface', cssVar: '--bg-surface-subtle', note: 'Recessed controls, table bands, code chips' },
  { name: 'Deep Atlas Chamber', cssVar: '--bg-chamber', note: 'Always-dark storytelling band (#0d1526 / #060b16)' },
  { name: 'Border Subtle', cssVar: '--border-subtle', note: '1px structural hairline rules' },
  { name: 'Border Strong', cssVar: '--border-strong', note: 'Focused inputs, outer specimen frames' },
]

const RADII = [
  { name: 'xs', value: '6px', cssVar: '--radius-xs', use: 'Badges, kbd, mono chips' },
  { name: 'sm', value: '10px', cssVar: '--radius-sm', use: 'Buttons, inputs, menus' },
  { name: 'md', value: '14px', cssVar: '--radius-md', use: 'Modals, nested blocks' },
  { name: 'lg', value: '20px', cssVar: '--radius-lg', use: 'Specimen cards, panels' },
  { name: 'xl', value: '28px', cssVar: '--radius-xl', use: 'Hero & story frames' },
  { name: 'pill', value: '9999px', cssVar: '--radius-pill', use: 'Tabs, status pills' },
]

export default function ThemePage({ onHome }: { onHome: () => void }) {
  const { theme, toggleTheme } = useTheme()
  const [copiedKey, setCopiedKey] = useState<string | null>(null)
  const [sampleTab, setSampleTab] = useState<'overview' | 'modules' | 'deep'>('modules')
  const [motionTick, setMotionTick] = useState(0)

  const copyToken = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text).catch(() => {})
    setCopiedKey(key)
    window.setTimeout(() => {
      setCopiedKey(prev => (prev === key ? null : prev))
    }, 1200)
  }

  return (
    <main className="theme-page">
      <section className="theme-hero">
        <div className="theme-hero-inner">
          <button type="button" className="theme-back-btn" onClick={onHome}>
            <ArrowLeftIcon size={14} /> Back to Home
          </button>
          <div className="theme-hero-row">
            <div>
              <h1>Tensor Specimen Design System</h1>
              <p className="theme-hero-lead">
                One universal theme shared across the landing page, 2D diagrams, inspector chrome, modals, and live walkthrough—anchored directly to the six rounded-box tensor roles in the 3D Atlas.
              </p>
            </div>
            <div className="theme-mode-switch-card">
              <span className="theme-meta-label">Active appearance</span>
              <button
                type="button"
                className="theme-primary-btn"
                onClick={toggleTheme}
              >
                Switch to {theme === 'dark' ? 'Light' : 'Dark'} mode
              </button>
            </div>
          </div>

          <div className="theme-specimen-strip" aria-hidden="true">
            {TENSOR_ROLES.map(role => (
              <div
                key={role.id}
                className={`theme-mini-block is-${role.id}`}
              >
                <span className="theme-mini-block-name">{role.id}</span>
                <code>{role.baseHex}</code>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="theme-content">
        <section className="theme-section" aria-labelledby="theme-colors-heading">
          <div className="theme-section-head">
            <h2 id="theme-colors-heading">Six Universal Tensor Roles</h2>
            <p>
              Every color in the interface traces back to <code>atlas/core.ts</code> so 2D diagrams, 3D WebGL2 blocks, chips, and narrative controls always speak the same visual language. Click any swatch to copy its CSS variable.
            </p>
          </div>

          <div className="theme-role-grid">
            {TENSOR_ROLES.map(role => {
              const isCopied = copiedKey === role.cssVar
              return (
                <button
                  key={role.id}
                  type="button"
                  className="theme-role-card"
                  onClick={() => copyToken(role.cssVar, `var(${role.cssVar})`)}
                >
                  <div className={`theme-role-swatch is-${role.id}`}>
                    <span className="theme-role-chip-deep" style={{ background: role.deepHex }} />
                    <span className="theme-role-copy">
                      {isCopied ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                      {isCopied ? 'Copied' : role.baseHex}
                    </span>
                  </div>
                  <div className="theme-role-body">
                    <strong>{role.name}</strong>
                    <code>{role.cssVar}</code>
                    <p>{role.role}</p>
                    <small>{role.usage}</small>
                  </div>
                </button>
              )
            })}
          </div>
        </section>

        <section className="theme-section" aria-labelledby="theme-surfaces-heading">
          <div className="theme-section-head">
            <h2 id="theme-surfaces-heading">Surfaces &amp; Drafting Borders</h2>
            <p>
              Light mode uses the 3D studio drafting paper (<code>#f5f7fb</code>); dark mode shifts to blueprint night (<code>#0b1120</code>). Story bands use the deep navy chamber to echo the contrast shift around the 3D Atlas.
            </p>
          </div>
          <div className="theme-surface-grid">
            {SURFACES.map(s => (
              <div key={s.cssVar} className="theme-surface-card">
                <div className="theme-surface-sample" style={{ background: `var(${s.cssVar})` }} />
                <div>
                  <strong>{s.name}</strong>
                  <code>{s.cssVar}</code>
                  <p>{s.note}</p>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="theme-section" aria-labelledby="theme-geometry-heading">
          <div className="theme-section-head">
            <h2 id="theme-geometry-heading">Rounded-Box Geometry &amp; Tactile Bevels</h2>
            <p>
              Flat rounded rectangles with subtle solid bottom lips mirror the chamfered rounded tensor boxes inside the 3D view—replacing blurry generic drop shadows and gradient washes.
            </p>
          </div>
          <div className="theme-radius-grid">
            {RADII.map(r => (
              <div key={r.name} className="theme-radius-tile">
                <div className="theme-radius-box" style={{ borderRadius: `var(${r.cssVar})` }}>
                  <span>{r.value}</span>
                </div>
                <strong>{r.name}</strong>
                <code>{r.cssVar}</code>
                <small>{r.use}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="theme-section" aria-labelledby="theme-type-heading">
          <div className="theme-section-head">
            <h2 id="theme-type-heading">Typography &amp; Shape Notation</h2>
            <p>
              Offline-safe system display and UI sans paired with tabular monospace reserved strictly for tensor shapes, repo IDs, and CSS tokens. Zero external CDN font fetches.
            </p>
          </div>
          <div className="theme-type-card">
            <div className="theme-type-row">
              <span className="theme-type-meta">Display · 800 · -0.035em</span>
              <span className="theme-sample-display">See inside every model.</span>
            </div>
            <div className="theme-type-row">
              <span className="theme-type-meta">Heading · 700 · -0.025em</span>
              <span className="theme-sample-h2">Gated DeltaNet &amp; Sparse MoE</span>
            </div>
            <div className="theme-type-row">
              <span className="theme-type-meta">Body · 400 · 15.5px / 1.6</span>
              <span className="theme-sample-body">
                Header-only HTTP Range requests read exact tensor dimensions and dtypes without downloading checkpoint weights.
              </span>
            </div>
            <div className="theme-type-row">
              <span className="theme-type-meta">Mono · Tabular Numerals</span>
              <code className="theme-sample-mono">model.layers.0.self_attn.q_proj.weight  [4096, 4096]  BF16</code>
            </div>
          </div>
        </section>

        <section className="theme-section" aria-labelledby="theme-primitives-heading">
          <div className="theme-section-head">
            <h2 id="theme-primitives-heading">Universal UI Primitives</h2>
            <p>
              Buttons, segmented toggles, modality badges, verification pills, and notes shared across Home, Viewer, Inspector, and Theme pages.
            </p>
          </div>
          <div className="theme-primitives-grid">
            <div className="theme-prim-card">
              <h3>Actions &amp; Toggles</h3>
              <div className="theme-prim-row">
                <button type="button" className="theme-primary-btn">Explore Model</button>
                <button type="button" className="theme-secondary-btn">Inspect Local</button>
                <button type="button" className="btn-report-error">Report Error</button>
              </div>
              <div className="theme-prim-row">
                <div className="theme-segmented" role="tablist" aria-label="Sample detail level">
                  {(['overview', 'modules', 'deep'] as const).map(k => (
                    <button
                      key={k}
                      type="button"
                      role="tab"
                      aria-selected={sampleTab === k}
                      className={`theme-seg-btn${sampleTab === k ? ' is-active' : ''}`}
                      onClick={() => setSampleTab(k)}
                    >
                      {k === 'overview' ? 'Overview' : k === 'modules' ? 'Modules' : 'Deep'}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="theme-prim-card">
              <h3>Modality &amp; Verification Badges</h3>
              <div className="theme-prim-row">
                <span className="theme-pill is-weight">LLM</span>
                <span className="theme-pill is-agg">MoE</span>
                <span className="theme-pill is-vision">Vision</span>
                <span className="theme-pill is-adapter">VLM</span>
                <span className="theme-pill is-act">SafeTensors Verified</span>
                <span className="theme-pill is-io">Config Estimate</span>
              </div>
              <p className="note">
                Zero Unicode emojis and zero gradients in SVGs or 2D diagrams. Use flat matte fills with crisp hairline borders and high-contrast ink tokens.
              </p>
            </div>
          </div>
        </section>

        <section className="theme-section" aria-labelledby="theme-motion-heading">
          <div className="theme-section-head">
            <h2 id="theme-motion-heading">Motion &amp; Reduced-Motion Contract</h2>
            <p>
              Motion answers user intent or scroll progression using <code>--ease-snap</code> (<code>cubic-bezier(0.22, 1, 0.36, 1)</code>). Under <code>prefers-reduced-motion: reduce</code>, transitions collapse instantly to the final state.
            </p>
          </div>
          <div className="theme-motion-card">
            <div className="theme-motion-stage" key={motionTick}>
              <div className="theme-motion-tile is-weight">Q [1,16,5,128]</div>
              <div className="theme-motion-tile is-act">K [1,8,5,128]</div>
              <div className="theme-motion-tile is-agg">Softmax</div>
              <div className="theme-motion-tile is-vision">Patch 16x16</div>
              <div className="theme-motion-tile is-adapter">Merger 2x2</div>
            </div>
            <button
              type="button"
              className="theme-secondary-btn"
              onClick={() => setMotionTick(t => t + 1)}
            >
              Replay Tensor Settle
            </button>
          </div>
        </section>
      </div>
    </main>
  )
}
