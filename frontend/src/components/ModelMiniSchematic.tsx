export type SchematicKind =
  | 'dense_llm'
  | 'moe'
  | 'mla'
  | 'hybrid'
  | 'enc_dec'
  | 'encoder'
  | 'vit'
  | 'cnn'
  | 'vision_det'
  | 'vlm_merger'
  | 'vlm_dual'
  | 'dit'
  | 'unet'
  | 'vae'
  | 'asr'
  | 'audio_codec'
  | 'ts_forecast'
  | 'spatial_3d'

interface ModelMiniSchematicProps {
  kind: SchematicKind
}

type RoleTone = 'w' | 'a' | 'g' | 'v' | 'p' | 'io' | 'dim'

const PALETTE: Record<RoleTone, { top: string; left: string; right: string; grid: string }> = {
  w: { top: '#7898ff', left: '#4d73f5', right: '#2944a6', grid: 'rgba(255,255,255,0.42)' },
  a: { top: '#4ee0b8', left: '#1cc495', right: '#0b785c', grid: 'rgba(255,255,255,0.46)' },
  g: { top: '#ffca6b', left: '#ff9a3c', right: '#bd5c10', grid: 'rgba(255,255,255,0.48)' },
  v: { top: '#bd9bff', left: '#9466eb', right: '#5a32a8', grid: 'rgba(255,255,255,0.42)' },
  p: { top: '#f78ec0', left: '#e55499', right: '#9e2561', grid: 'rgba(255,255,255,0.44)' },
  io: { top: '#d2dbe8', left: '#9fb0c7', right: '#5f718a', grid: 'rgba(255,255,255,0.42)' },
  dim: { top: '#cbd5e1', left: '#94a3b8', right: '#64748b', grid: 'rgba(255,255,255,0.22)' },
}

const ORANGE_TRIM = '#ff9a42'

/** Isometric projection centered inside viewBox 0 0 240 112 */
function iso(x: number, y: number, z: number, ox = 120, oy = 76): [number, number] {
  const px = ox + (x - y) * 0.866
  const py = oy + (x + y) * 0.44 - z
  return [Number(px.toFixed(1)), Number(py.toFixed(1))]
}

function pts(list: [number, number][]): string {
  return list.map(([x, y]) => `${x},${y}`).join(' ')
}

interface BoxProps {
  x: number
  y: number
  z?: number
  dx: number
  dy: number
  dz: number
  tone: RoleTone
  cols?: number
  rows?: number
  trim?: boolean
  ox?: number
  oy?: number
  opacity?: number
}

/** True 3D isometric extruded tensor block with white cell gridlines + optional orange 256-cell rim. */
function IsoBox({
  x,
  y,
  z = 0,
  dx,
  dy,
  dz,
  tone,
  cols = 2,
  rows = 2,
  trim = true,
  ox = 120,
  oy = 76,
  opacity = 1,
}: BoxProps) {
  const c = PALETTE[tone]
  const p000 = iso(x, y, z, ox, oy)
  const p100 = iso(x + dx, y, z, ox, oy)
  const p010 = iso(x, y + dy, z, ox, oy)
  const p110 = iso(x + dx, y + dy, z, ox, oy)
  const p001 = iso(x, y, z + dz, ox, oy)
  const p101 = iso(x + dx, y, z + dz, ox, oy)
  const p011 = iso(x, y + dy, z + dz, ox, oy)
  const p111 = iso(x + dx, y + dy, z + dz, ox, oy)

  // Grid subdivisions on left (y+dy front-left) and right (x+dx front-right) and top faces
  const gridLines: JSX.Element[] = []
  for (let i = 1; i < cols; i++) {
    const t = i / cols
    const a1 = iso(x + dx * t, y, z + dz, ox, oy)
    const a2 = iso(x + dx * t, y + dy, z + dz, ox, oy)
    const a3 = iso(x + dx * t, y + dy, z, ox, oy)
    gridLines.push(
      <line key={`tc-${i}`} x1={a1[0]} y1={a1[1]} x2={a2[0]} y2={a2[1]} stroke={c.grid} strokeWidth="0.65" />,
      <line key={`lc-${i}`} x1={a2[0]} y1={a2[1]} x2={a3[0]} y2={a3[1]} stroke={c.grid} strokeWidth="0.65" />
    )
  }
  for (let j = 1; j < rows; j++) {
    const t = j / rows
    const b1 = iso(x, y + dy * t, z + dz, ox, oy)
    const b2 = iso(x + dx, y + dy * t, z + dz, ox, oy)
    const b3 = iso(x + dx, y + dy * t, z, ox, oy)
    gridLines.push(
      <line key={`tr-${j}`} x1={b1[0]} y1={b1[1]} x2={b2[0]} y2={b2[1]} stroke={c.grid} strokeWidth="0.65" />,
      <line key={`rr-${j}`} x1={b2[0]} y1={b2[1]} x2={b3[0]} y2={b3[1]} stroke={c.grid} strokeWidth="0.65" />
    )
  }
  if (dz >= 18) {
    const hz = z + dz * 0.5
    const h0 = iso(x, y + dy, hz, ox, oy)
    const h1 = iso(x + dx, y + dy, hz, ox, oy)
    const h2 = iso(x + dx, y, hz, ox, oy)
    gridLines.push(
      <line key="hl" x1={h0[0]} y1={h0[1]} x2={h1[0]} y2={h1[1]} stroke={c.grid} strokeWidth="0.6" />,
      <line key="hr" x1={h1[0]} y1={h1[1]} x2={h2[0]} y2={h2[1]} stroke={c.grid} strokeWidth="0.6" />
    )
  }

  // Ground shadow offset
  const sh = [iso(x + 2, y + 4, 0, ox, oy), iso(x + dx + 2, y + 4, 0, ox, oy), iso(x + dx + 2, y + dy + 4, 0, ox, oy), iso(x + 2, y + dy + 4, 0, ox, oy)]
  const strokeCol = trim ? ORANGE_TRIM : 'rgba(15,23,42,0.35)'

  return (
    <g opacity={opacity} className="iso-block">
      {z === 0 && <polygon points={pts(sh)} fill="rgba(15,23,42,0.16)" />}
      {/* Left front face (y + dy) */}
      <polygon points={pts([p010, p110, p111, p011])} fill={c.left} />
      {/* Right depth face (x + dx) */}
      <polygon points={pts([p100, p110, p111, p101])} fill={c.right} />
      {/* Top face */}
      <polygon points={pts([p001, p101, p111, p011])} fill={c.top} />
      {gridLines}
      {/* Crisp chamfered outer edges matching live 3D walkthrough */}
      <polygon
        points={pts([p001, p101, p111, p011])}
        fill="none"
        stroke={strokeCol}
        strokeWidth={trim ? 0.95 : 0.7}
        strokeLinejoin="round"
      />
      <line x1={p011[0]} y1={p011[1]} x2={p010[0]} y2={p010[1]} stroke={strokeCol} strokeWidth={trim ? 0.85 : 0.65} />
      <line x1={p111[0]} y1={p111[1]} x2={p110[0]} y2={p110[1]} stroke={strokeCol} strokeWidth={trim ? 0.95 : 0.7} />
      <line x1={p101[0]} y1={p101[1]} x2={p100[0]} y2={p100[1]} stroke={strokeCol} strokeWidth={trim ? 0.85 : 0.65} />
      <line x1={p010[0]} y1={p010[1]} x2={p110[0]} y2={p110[1]} stroke="rgba(15,23,42,0.22)" strokeWidth="0.6" />
      <line x1={p110[0]} y1={p110[1]} x2={p100[0]} y2={p100[1]} stroke="rgba(15,23,42,0.22)" strokeWidth="0.6" />
      {/* keep unused corner reference minimal */}
      <circle cx={p000[0]} cy={p000[1]} r="0" />
    </g>
  )
}

function Beam({
  a,
  b,
  color = ORANGE_TRIM,
  dashed = false,
  ox = 120,
  oy = 76,
}: {
  a: [number, number, number]
  b: [number, number, number]
  color?: string
  dashed?: boolean
  ox?: number
  oy?: number
}) {
  const p1 = iso(a[0], a[1], a[2], ox, oy)
  const p2 = iso(b[0], b[1], b[2], ox, oy)
  return (
    <line
      x1={p1[0]}
      y1={p1[1]}
      x2={p2[0]}
      y2={p2[1]}
      stroke={color}
      strokeWidth="1.6"
      strokeDasharray={dashed ? '3 2.5' : undefined}
      strokeLinecap="round"
    />
  )
}

export default function ModelMiniSchematic({ kind }: ModelMiniSchematicProps) {
  return (
    <div className="gallery-schematic-frame is-iso" aria-hidden="true">
      <svg viewBox="0 0 240 112" className="gallery-schematic-svg" fill="none">
        {renderIsoModel(kind)}
      </svg>
    </div>
  )
}

function renderIsoModel(kind: SchematicKind) {
  switch (kind) {
    case 'dense_llm':
      // Signature 3D W_Q/W_K/W_V slabs + emerald Q/K/V + SwiGLU block + amber softmax
      return (
        <g>
          <Beam a={[-56, 0, 12]} b={[58, 0, 12]} color="#94a3b8" dashed />
          <IsoBox x={-64} y={-14} dx={16} dy={28} dz={28} tone="io" cols={2} rows={2} trim={false} />
          <IsoBox x={-40} y={-24} dx={14} dy={48} dz={38} tone="w" cols={2} rows={4} />
          <IsoBox x={-22} y={-18} dx={14} dy={36} dz={26} tone="w" cols={2} rows={3} />
          <IsoBox x={-4} y={-16} dx={14} dy={32} dz={18} tone="g" cols={2} rows={2} />
          <IsoBox x={16} y={-18} dx={16} dy={36} dz={42} tone="a" cols={2} rows={3} />
          <IsoBox x={38} y={-20} dx={18} dy={40} dz={48} tone="w" cols={2} rows={4} />
        </g>
      )

    case 'moe':
      // Glowing amber Router slab fanning beams to 4 parallel 3D expert towers (2 lit, 2 dim)
      return (
        <g>
          <IsoBox x={-60} y={-14} dx={16} dy={28} dz={26} tone="io" cols={2} rows={2} trim={false} />
          <Beam a={[-20, 0, 18]} b={[14, -36, 18]} color="#ff9a3c" />
          <Beam a={[-20, 0, 18]} b={[14, -12, 14]} color="#94a3b8" dashed />
          <Beam a={[-20, 0, 18]} b={[14, 14, 22]} color="#ff9a3c" />
          <Beam a={[-20, 0, 18]} b={[14, 38, 12]} color="#94a3b8" dashed />
          <IsoBox x={-34} y={-14} dx={18} dy={28} dz={36} tone="g" cols={2} rows={3} />
          <IsoBox x={12} y={-46} dx={28} dy={16} dz={38} tone="w" cols={3} rows={2} />
          <IsoBox x={12} y={-22} dx={28} dy={16} dz={16} tone="dim" cols={2} rows={2} trim={false} opacity={0.92} />
          <IsoBox x={12} y={4} dx={28} dy={16} dz={42} tone="p" cols={3} rows={2} />
          <IsoBox x={12} y={28} dx={28} dy={16} dz={14} tone="dim" cols={2} rows={2} trim={false} opacity={0.92} />
          <IsoBox x={48} y={-14} dx={16} dy={28} dz={30} tone="a" cols={2} rows={2} />
        </g>
      )

    case 'mla':
      // Wide matrix -> pinched amber c_KV latent cube -> expanded matrix + shared emerald + routed experts
      return (
        <g>
          <IsoBox x={-64} y={-22} dx={16} dy={44} dz={36} tone="w" cols={2} rows={4} />
          <Beam a={[-48, 0, 18]} b={[-24, 0, 14]} color="#ff9a3c" />
          <IsoBox x={-26} y={-10} dx={18} dy={20} dz={22} tone="g" cols={2} rows={2} />
          <Beam a={[-8, 0, 14]} b={[14, 0, 20]} color="#4d73f5" />
          <IsoBox x={10} y={-26} dx={16} dy={52} dz={32} tone="w" cols={2} rows={4} />
          <IsoBox x={34} y={-34} dx={24} dy={18} dz={34} tone="a" cols={2} rows={2} />
          <IsoBox x={34} y={-8} dx={24} dy={16} dz={42} tone="w" cols={2} rows={2} />
          <IsoBox x={34} y={18} dx={24} dy={16} dz={14} tone="dim" cols={2} rows={2} trim={false} opacity={0.92} />
        </g>
      )

    case 'hybrid':
      // Alternating emerald Gated DeltaNet recurrent slabs & tall cobalt Attention monoliths + amber MoE
      return (
        <g>
          <Beam a={[-60, 0, 16]} b={[56, 0, 16]} color="#1cc495" dashed />
          <IsoBox x={-64} y={-14} dx={14} dy={28} dz={28} tone="a" cols={2} rows={2} />
          <IsoBox x={-42} y={-14} dx={14} dy={28} dz={28} tone="a" cols={2} rows={2} />
          <IsoBox x={-20} y={-14} dx={14} dy={28} dz={28} tone="a" cols={2} rows={2} />
          <IsoBox x={2} y={-22} dx={18} dy={44} dz={48} tone="w" cols={2} rows={4} />
          <IsoBox x={28} y={-16} dx={16} dy={32} dz={34} tone="g" cols={2} rows={2} />
          <IsoBox x={50} y={-14} dx={14} dy={28} dz={28} tone="a" cols={2} rows={2} />
        </g>
      )

    case 'enc_dec':
      // Twin 3D towers bridged by glowing rose cross-attention beams
      return (
        <g>
          <IsoBox x={-52} y={-24} dx={30} dy={40} dz={16} tone="w" cols={3} rows={3} />
          <IsoBox x={-52} y={-24} z={18} dx={30} dy={40} dz={16} tone="w" cols={3} rows={3} />
          <IsoBox x={-52} y={-24} z={36} dx={30} dy={40} dz={12} tone="a" cols={3} rows={2} />
          <Beam a={[-22, -4, 42]} b={[18, -4, 28]} color="#ed5da0" dashed />
          <Beam a={[-22, 12, 24]} b={[18, 12, 28]} color="#ed5da0" dashed />
          <IsoBox x={18} y={-24} dx={30} dy={40} dz={16} tone="g" cols={3} rows={3} />
          <IsoBox x={18} y={-24} z={18} dx={30} dy={40} dz={16} tone="p" cols={3} rows={3} />
          <IsoBox x={18} y={-24} z={36} dx={30} dy={40} dz={16} tone="w" cols={3} rows={3} />
        </g>
      )

    case 'encoder':
      // Row of symmetric bidirectional emerald/cobalt token monoliths linked by cross arcs
      return (
        <g>
          <Beam a={[-50, -18, 32]} b={[30, -18, 32]} color="#4d73f5" />
          <Beam a={[-50, 14, 32]} b={[30, 14, 32]} color="#1cc495" />
          <IsoBox x={-58} y={-22} dx={14} dy={16} dz={30} tone="w" cols={1} rows={2} />
          <IsoBox x={-34} y={-22} dx={14} dy={16} dz={30} tone="a" cols={1} rows={2} />
          <IsoBox x={-10} y={-22} dx={14} dy={16} dz={36} tone="g" cols={1} rows={2} />
          <IsoBox x={14} y={-22} dx={14} dy={16} dz={30} tone="a" cols={1} rows={2} />
          <IsoBox x={-58} y={6} dx={14} dy={16} dz={22} tone="a" cols={1} rows={2} />
          <IsoBox x={-34} y={6} dx={14} dy={16} dz={28} tone="w" cols={1} rows={2} />
          <IsoBox x={-10} y={6} dx={14} dy={16} dz={24} tone="w" cols={1} rows={2} />
          <IsoBox x={14} y={6} dx={14} dy={16} dz={30} tone="w" cols={1} rows={2} />
          <IsoBox x={40} y={-10} dx={18} dy={22} dz={34} tone="g" cols={2} rows={2} />
        </g>
      )

    case 'vit':
      // 3D isometric violet patch tile mosaic feeding vertical emerald/violet ViT slabs + gold CLS
      return (
        <g>
          {[0, 1, 2].map(r =>
            [0, 1, 2].map(c => (
              <IsoBox
                key={`vp-${r}-${c}`}
                x={-62 + c * 15}
                y={-22 + r * 15}
                dx={13}
                dy={13}
                dz={(r + c) % 2 === 0 ? 10 : 18}
                tone={r === 0 && c === 0 ? 'g' : 'v'}
                cols={1}
                rows={1}
                trim={(r + c) % 2 === 0}
              />
            ))
          )}
          <Beam a={[-14, 0, 12]} b={[10, 0, 20]} color="#9466eb" />
          <IsoBox x={8} y={-18} dx={18} dy={36} dz={40} tone="v" cols={2} rows={3} />
          <IsoBox x={34} y={-14} dx={18} dy={28} dz={30} tone="a" cols={2} rows={2} />
        </g>
      )

    case 'cnn':
      // Stepped 3D spatial pyramid shrinking HxW while growing deeper in channels
      return (
        <g>
          <IsoBox x={-64} y={-28} dx={16} dy={56} dz={16} tone="v" cols={1} rows={4} />
          <IsoBox x={-40} y={-24} dx={20} dy={48} dz={24} tone="v" cols={2} rows={4} />
          <IsoBox x={-12} y={-18} dx={24} dy={36} dz={34} tone="w" cols={2} rows={3} />
          <IsoBox x={20} y={-12} dx={28} dy={24} dz={44} tone="a" cols={3} rows={2} />
          <IsoBox x={54} y={-10} dx={14} dy={20} dz={28} tone="g" cols={1} rows={2} />
        </g>
      )

    case 'vision_det':
      // Backbone pyramid + floating amber query cubes + emerald mask output slab
      return (
        <g>
          <IsoBox x={-62} y={-24} dx={18} dy={48} dz={18} tone="v" cols={2} rows={4} />
          <IsoBox x={-36} y={-18} dx={20} dy={36} dz={28} tone="v" cols={2} rows={3} />
          <IsoBox x={-4} y={-28} z={34} dx={12} dy={12} dz={12} tone="g" cols={1} rows={1} />
          <IsoBox x={14} y={-22} z={38} dx={12} dy={12} dz={12} tone="g" cols={1} rows={1} />
          <Beam a={[2, -22, 34]} b={[6, 2, 24]} color="#ff9a3c" dashed />
          <IsoBox x={-6} y={-16} dx={26} dy={34} dz={26} tone="p" cols={2} rows={3} />
          <IsoBox x={30} y={-20} dx={28} dy={40} dz={14} tone="a" cols={3} rows={3} />
        </g>
      )

    case 'vlm_merger':
      // Violet ViT tower -> bold Rose 2x2 Spatial Merger -> fused Cobalt LLM monoliths
      return (
        <g>
          <IsoBox x={-62} y={-32} dx={24} dy={24} dz={26} tone="v" cols={2} rows={2} />
          <Beam a={[-38, -20, 14]} b={[-20, -14, 18]} color="#9466eb" />
          <IsoBox x={-22} y={-26} dx={22} dy={22} dz={28} tone="p" cols={2} rows={2} />
          <IsoBox x={-62} y={6} dx={60} dy={18} dz={18} tone="io" cols={4} rows={1} trim={false} />
          <Beam a={[0, -14, 18]} b={[18, -4, 24]} color="#ed5da0" />
          <Beam a={[-2, 14, 10]} b={[18, 4, 24]} color="#4d73f5" />
          <IsoBox x={18} y={-20} dx={24} dy={40} dz={46} tone="w" cols={2} rows={4} />
          <IsoBox x={48} y={-12} dx={16} dy={24} dz={32} tone="a" cols={2} rows={2} />
        </g>
      )

    case 'vlm_dual':
      // Parallel Violet Vision Tower & Cobalt Text Tower meeting at Rose cosine cube
      return (
        <g>
          <IsoBox x={-56} y={-34} dx={44} dy={20} dz={28} tone="v" cols={3} rows={2} />
          <IsoBox x={-56} y={14} dx={44} dy={20} dz={28} tone="w" cols={3} rows={2} />
          <Beam a={[-12, -24, 16]} b={[14, -4, 18]} color="#9466eb" />
          <Beam a={[-12, 24, 16]} b={[14, 4, 18]} color="#4d73f5" />
          <IsoBox x={12} y={-14} dx={24} dy={28} dz={32} tone="p" cols={2} rows={2} />
          <IsoBox x={44} y={-14} dx={18} dy={28} dz={22} tone="a" cols={2} rows={2} />
        </g>
      )

    case 'dit':
      // Dual-stream Violet + Cobalt conditioning entering amber MMDiT cube -> emerald VAE slab
      return (
        <g>
          <IsoBox x={-62} y={-30} dx={28} dy={20} dz={24} tone="v" cols={2} rows={2} />
          <IsoBox x={-62} y={10} dx={28} dy={20} dz={24} tone="p" cols={2} rows={2} />
          <Beam a={[-34, -20, 12]} b={[-12, -8, 22]} color="#9466eb" />
          <Beam a={[-34, 20, 12]} b={[-12, 8, 22]} color="#ed5da0" />
          <IsoBox x={-14} y={-22} dx={36} dy={44} dz={42} tone="g" cols={3} rows={3} />
          <Beam a={[22, 0, 22]} b={[36, 0, 18]} color="#1cc495" />
          <IsoBox x={36} y={-22} dx={24} dy={44} dz={30} tone="a" cols={2} rows={3} />
        </g>
      )

    case 'unet':
      // Dramatic U-shaped 3D valley with rose skip-connection beams across heights
      return (
        <g>
          <Beam a={[-50, 0, 44]} b={[50, 0, 44]} color="#ed5da0" dashed />
          <Beam a={[-28, 0, 28]} b={[28, 0, 28]} color="#ed5da0" dashed />
          <IsoBox x={-60} y={-16} dx={18} dy={32} dz={48} tone="v" cols={2} rows={3} />
          <IsoBox x={-36} y={-16} dx={16} dy={32} dz={30} tone="v" cols={2} rows={2} />
          <IsoBox x={-14} y={-14} dx={28} dy={28} dz={16} tone="g" cols={2} rows={2} />
          <IsoBox x={20} y={-16} dx={16} dy={32} dz={30} tone="w" cols={2} rows={2} />
          <IsoBox x={42} y={-16} dx={18} dy={32} dz={48} tone="w" cols={2} rows={3} />
        </g>
      )

    case 'vae':
      // Symmetric shrinking-then-growing 3D encoder/decoder with luminous emerald latent core
      return (
        <g>
          <IsoBox x={-64} y={-26} dx={16} dy={52} dz={40} tone="v" cols={1} rows={4} />
          <IsoBox x={-42} y={-18} dx={18} dy={36} dz={28} tone="v" cols={2} rows={3} />
          <IsoBox x={-12} y={-10} dx={24} dy={20} dz={18} tone="a" cols={2} rows={2} />
          <IsoBox x={24} y={-18} dx={18} dy={36} dz={28} tone="w" cols={2} rows={3} />
          <IsoBox x={48} y={-26} dx={16} dy={52} dz={40} tone="w" cols={1} rows={4} />
        </g>
      )

    case 'asr':
      // 3D emerald mel-spectrogram skyline feeding cross-linked encoder & decoder blocks
      return (
        <g>
          {[18, 34, 14, 42, 26, 20].map((h, i) => (
            <IsoBox
              key={`mb-${i}`}
              x={-66 + i * 9}
              y={-12}
              dx={7}
              dy={24}
              dz={h}
              tone="a"
              cols={1}
              rows={2}
              trim={i === 3}
            />
          ))}
          <Beam a={[-12, 0, 22]} b={[8, 0, 22]} color="#ed5da0" dashed />
          <IsoBox x={6} y={-18} dx={22} dy={36} dz={40} tone="g" cols={2} rows={3} />
          <IsoBox x={36} y={-18} dx={24} dy={36} dz={44} tone="w" cols={2} rows={3} />
        </g>
      )

    case 'audio_codec':
      // Stacked 3D amber RVQ codebook trays flanked by emerald Conv blocks
      return (
        <g>
          <IsoBox x={-60} y={-16} dx={22} dy={32} dz={34} tone="a" cols={2} rows={2} />
          <IsoBox x={-24} y={-22} z={0} dx={48} dy={44} dz={10} tone="g" cols={4} rows={3} />
          <IsoBox x={-24} y={-22} z={14} dx={48} dy={44} dz={10} tone="g" cols={4} rows={3} />
          <IsoBox x={-24} y={-22} z={28} dx={48} dy={44} dz={10} tone="g" cols={4} rows={3} />
          <IsoBox x={36} y={-16} dx={22} dy={32} dz={34} tone="w" cols={2} rows={2} />
        </g>
      )

    case 'ts_forecast':
      // Stepped 3D emerald historical bars -> amber patch block -> rising cobalt forecast skyline
      return (
        <g>
          {[14, 24, 18, 30].map((h, i) => (
            <IsoBox key={`th-${i}`} x={-62 + i * 14} y={-12} dx={11} dy={24} dz={h} tone="a" cols={1} rows={2} />
          ))}
          <IsoBox x={-2} y={-18} dx={22} dy={36} dz={38} tone="g" cols={2} rows={2} />
          {[32, 42, 50].map((h, i) => (
            <IsoBox key={`tf-${i}`} x={26 + i * 14} y={-12} dx={11} dy={24} dz={h} tone="w" cols={1} rows={2} />
          ))}
        </g>
      )

    case 'spatial_3d':
      // Multi-view floating violet tiles + bold 3D triplane orthogonal cube
      return (
        <g>
          <IsoBox x={-62} y={-24} z={16} dx={22} dy={24} dz={8} tone="v" cols={2} rows={2} />
          <IsoBox x={-52} y={6} z={6} dx={22} dy={24} dz={8} tone="v" cols={2} rows={2} />
          <Beam a={[-30, -10, 20]} b={[0, 0, 24]} color="#9466eb" />
          <Beam a={[-28, 18, 12]} b={[0, 0, 24]} color="#9466eb" />
          {/* Orthogonal 3D Triplane assembly */}
          <IsoBox x={0} y={-26} z={0} dx={52} dy={52} dz={6} tone="a" cols={4} rows={4} />
          <IsoBox x={22} y={-26} z={6} dx={6} dy={52} dz={40} tone="w" cols={1} rows={4} />
          <IsoBox x={0} y={-3} z={6} dx={52} dy={6} dz={40} tone="p" cols={4} rows={1} />
        </g>
      )
  }
}
