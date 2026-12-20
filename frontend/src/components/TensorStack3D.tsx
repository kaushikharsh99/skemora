interface TensorStack3DProps {
  activeTab: 'range' | 'index' | 'config'
}

const SLABS = [
  { key: 'header', label: 'HEADER JSON', sub: '0 - 18 KB', cls: 'is-header' },
  { key: 'qkv', label: 'W_Q / W_K / W_V', sub: 'BF16 [4096, 4096]', cls: 'is-weight' },
  { key: 'norm', label: 'RMSNorm', sub: 'BF16 [4096]', cls: 'is-agg' },
  { key: 'vision', label: 'ViT Patch', sub: 'Conv2d [1152, 3]', cls: 'is-vision' },
  { key: 'proj', label: 'Merger MLP', sub: 'BF16 [4096, 4608]', cls: 'is-adapter' },
] as const

/**
 * Interactive 3D-extruded isometric SafeTensors slab stack rendered purely with
 * CSS 3D transforms + flat cell-grid lines matching the WebGL2 3D Tensor Atlas.
 */
export default function TensorStack3D({ activeTab }: TensorStack3DProps) {
  return (
    <div
      className={`tstack-scene is-mode-${activeTab}`}
      role="img"
      aria-label="3D isometric SafeTensors checkpoint slab stack with header slab lifted out"
    >
      <div className="tstack-grid-floor" aria-hidden="true" />
      <div className="tstack-rig">
        {SLABS.map((slab, idx) => {
          const isHeader = idx === 0
          return (
            <div
              key={slab.key}
              className={`tstack-slab ${slab.cls}${isHeader ? ' is-lifted' : ''}`}
              style={{ '--slab-z': `${(SLABS.length - 1 - idx) * 28}px` } as React.CSSProperties}
            >
              <div className="tstack-face-top">
                <span className="tstack-label">{slab.label}</span>
                <code>{slab.sub}</code>
              </div>
              <div className="tstack-face-front" />
              <div className="tstack-face-side" />
            </div>
          )
        })}
      </div>
      <div className="tstack-hud-tag">
        <span className="tstack-hud-dot" />
        <span>
          {activeTab === 'range'
            ? 'HTTP Range · 0.0001% fetched'
            : activeTab === 'index'
              ? 'Shard map · 5 slabs indexed'
              : 'config.json · scalars fused'}
        </span>
      </div>
    </div>
  )
}
