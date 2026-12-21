import { useEffect, useState } from 'react'

const C = {
  weight: '#3d6338',
  weightDark: 'var(--tensor-weight-ink, #244020)',
  act: '#3b8c7a',
  actDark: 'var(--tensor-act-ink, #175245)',
  agg: '#cf973c',
  aggDark: 'var(--tensor-agg-ink, #70490f)',
  vision: '#5c6a8e',
  visionDark: 'var(--tensor-vision-ink, #323e5c)',
  adapter: '#b36b58',
  adapterDark: 'var(--tensor-adapter-ink, #6e382b)',
  ink: 'var(--text-main, #1b2415)',
  onAmber: '#1b2415',
  muted: 'var(--text-subtle, #636d57)',
  hot: '#d9923b',
  empty: 'var(--bg-surface-subtle, #e9e6d3)',
}

function useSvgTick(intervalMs: number, period: number, active = true): number {
  const [t, setT] = useState(0)
  useEffect(() => {
    setT(0)
  }, [intervalMs, period])
  useEffect(() => {
    if (!active || typeof window === 'undefined') return
    const id = window.setInterval(() => setT(v => (v + 1) % period), intervalMs)
    return () => window.clearInterval(id)
  }, [intervalMs, period, active])
  return t
}

function hashVal(i: number, j: number, seed: number): number {
  const x = Math.sin(i * 127.1 + j * 311.7 + seed * 74.7) * 43758.5453
  return (x - Math.floor(x)) * 2 - 1
}

/** VAE Gaussian latent moments (mu, logvar) + differentiable reparameterization sample z = mu + sigma * eps */
export function VaeReparamVisual({ shape, isDecode = false, playing = true, speed = 1 }: {
  shape: string
  isDecode?: boolean
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(110, Math.round(320 / Math.max(0.25, speed))), 12, playing)
  const activeChannel = t % 4
  const epsAngle = (t / 12) * Math.PI * 2
  const epsVal = (Math.sin(epsAngle) * 0.9).toFixed(2)
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={isDecode ? 'VAE Latent Unscaling' : 'VAE Reparameterization'}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        {isDecode ? 'Post-Quant Unscale: z_0 / scale -> spatial decoder channels' : 'VAE Probabilistic Latent Sampling: z_0 = mu + exp(0.5 * logvar) * eps'}
      </text>

      {/* mu column vector */}
      <g>
        <text x={82} y={56} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.actDark}>mean (mu)</text>
        {[0, 1, 2, 3].map(i => (
          <rect key={i} x={56} y={66 + i * 32} width={52} height={26} rx={5} fill={C.act} opacity={i === activeChannel ? 1 : 0.45} stroke={i === activeChannel ? C.hot : C.actDark} strokeWidth={i === activeChannel ? 2.2 : 1} />
        ))}
        <text x={82} y={208} textAnchor="middle" fontSize={10} fill={C.muted}>center coords</text>
      </g>

      {/* sigma column vector */}
      <g>
        <text x={174} y={56} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.aggDark}>std (sigma)</text>
        {[0, 1, 2, 3].map(i => (
          <rect key={i} x={148} y={66 + i * 32} width={52} height={26} rx={5} fill={C.agg} opacity={i === activeChannel ? 1 : 0.45} stroke={i === activeChannel ? C.hot : C.aggDark} strokeWidth={i === activeChannel ? 2.2 : 1} />
        ))}
        <text x={174} y={208} textAnchor="middle" fontSize={10} fill={C.muted}>variance spread</text>
      </g>

      {/* Gaussian Bell & eps */}
      <g>
        <rect x={232} y={76} width={156} height={110} rx={12} fill="var(--bg-app, #f3f1e2)" stroke={C.visionDark} strokeWidth={1.4} />
        <path d="M 248 164 Q 278 162 294 114 Q 310 72 326 114 Q 342 162 372 164" fill="none" stroke={C.vision} strokeWidth={2.5} />
        <circle cx={310 + Math.sin(epsAngle) * 28} cy={126 + Math.abs(Math.cos(epsAngle)) * 24} r={5.5} fill={C.hot} />
        <text x={310} y={100} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.ink}>eps ~ N(0, I)</text>
        <text x={310} y={178} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.visionDark}>{`eps = ${epsVal}`}</text>
      </g>

      <line x1={392} y1={131} x2={446} y2={131} stroke={C.hot} strokeWidth={2.5} />
      <polygon points="452,131 441,125 441,137" fill={C.hot} />

      {/* Latent 4x4 grid */}
      <g>
        <text x={526} y={56} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.visionDark}>Latent z_0</text>
        {[0, 1, 2, 3].map(r =>
          [0, 1, 2, 3].map(c => {
            const hl = r === activeChannel
            return (
              <rect
                key={`${r}-${c}`}
                x={466 + c * 30}
                y={68 + r * 30}
                width={26}
                height={26}
                rx={4}
                fill={hl ? C.vision : C.act}
                opacity={0.45 + 0.55 * Math.abs(hashVal(r, c + t, 5))}
                stroke={hl ? C.hot : 'none'}
                strokeWidth={hl ? 2 : 0}
              />
            )
          })
        )}
        <text x={526} y={208} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
          {shape.slice(0, 26)}
        </text>
      </g>

      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted}>
        {isDecode ? 'Rescales latent grid z_0 by VAE scale_factor into 512 decoder feature channels' : 'Smooth Gaussian KL regularization prevents gaps between encoded image codes'}
      </text>
    </svg>
  )
}

/** VAE Encoder / Decoder multi-scale spatial pyramid compression & expansion */
export function VaeSpatialVisual({ title, shape, isUpsample = false, playing = true, speed = 1 }: {
  title: string
  shape: string
  isUpsample?: boolean
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(140, Math.round(450 / Math.max(0.25, speed))), 8, playing)
  const stage = t % 4
  const scales = isUpsample
    ? [
        { label: 'H/8 x W/8', size: 36, ch: '512ch' },
        { label: 'H/4 x W/4', size: 54, ch: '256ch' },
        { label: 'H/2 x W/2', size: 78, ch: '128ch' },
        { label: 'H x W RGB', size: 108, ch: '3ch' },
      ]
    : [
        { label: 'H x W RGB', size: 108, ch: '3ch' },
        { label: 'H/2 x W/2', size: 78, ch: '128ch' },
        { label: 'H/4 x W/4', size: 54, ch: '256ch' },
        { label: 'H/8 Latent', size: 36, ch: '4ch' },
      ]
  const xs = [90, 235, 380, 535]
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        {isUpsample ? 'VAE Spatial Upsample Pyramid (8x Expansion -> Pixels)' : 'VAE Spatial Downsample Pyramid (Pixels -> 8x Latent)'}
      </text>
      {scales.map((sc, idx) => {
        const active = idx === stage
        const done = idx < stage
        const cy = 142
        const half = sc.size / 2
        const color = idx === 3 && isUpsample ? C.act : idx === 3 && !isUpsample ? C.vision : C.weight
        return (
          <g key={sc.label}>
            <rect
              x={xs[idx] - half}
              y={cy - half}
              width={sc.size}
              height={sc.size}
              rx={7}
              fill={color}
              opacity={active ? 0.95 : done ? 0.72 : 0.35}
              stroke={active ? C.hot : C.ink}
              strokeWidth={active ? 2.5 : 1}
            />
            <text x={xs[idx]} y={cy + 4} textAnchor="middle" fontSize={10.5} fontWeight={800} fill="#ffffff">
              {sc.ch}
            </text>
            <text x={xs[idx]} y={cy + half + 18} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={active ? C.hot : C.muted}>
              {sc.label}
            </text>
            {idx < 3 && (
              <g>
                <line
                  x1={xs[idx] + half + 6}
                  y1={cy}
                  x2={xs[idx + 1] - scales[idx + 1].size / 2 - 8}
                  y2={cy}
                  stroke={idx < stage ? C.hot : C.muted}
                  strokeWidth={idx === stage - 1 ? 2.4 : 1.4}
                />
                <polygon
                  points={`${xs[idx + 1] - scales[idx + 1].size / 2 - 4},${cy} ${xs[idx + 1] - scales[idx + 1].size / 2 - 11},${cy - 4} ${xs[idx + 1] - scales[idx + 1].size / 2 - 11},${cy + 4}`}
                  fill={idx < stage ? C.hot : C.muted}
                />
              </g>
            )}
          </g>
        )
      })}
      <text x={320} y={272} textAnchor="middle" fontSize={11} fontWeight={600} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {`Active stage ${stage + 1}/4 · Output: ${shape.slice(0, 36)}`}
      </text>
    </svg>
  )
}

/** U-Net encoder down-pyramid -> bottleneck -> skip bridge concatenation -> decoder up-pyramid */
export function UnetSkipVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(140, Math.round(380 / Math.max(0.25, speed))), 8, playing)
  const step = t % 6
  const levels = [
    { label: 'Scale 1 (H/8)', w: 66, downY: 56, upY: 56 },
    { label: 'Scale 2 (H/16)', w: 54, downY: 118, upY: 118 },
    { label: 'Bottleneck (H/32)', w: 80, downY: 194, upY: 194 },
  ]
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        U-Net Encoder-Decoder Skip-Connection Concatenation
      </text>

      {/* Down blocks */}
      {[0, 1].map(idx => {
        const lv = levels[idx]
        const active = step === idx
        return (
          <g key={`d-${idx}`}>
            <rect x={140 - lv.w / 2} y={lv.downY} width={lv.w} height={38} rx={7} fill={C.vision} opacity={active ? 1 : 0.65} stroke={active ? C.hot : C.visionDark} strokeWidth={active ? 2.5 : 1.2} />
            <text x={140} y={lv.downY + 23} textAnchor="middle" fontSize={10.5} fontWeight={800} fill="#ffffff">{`Down ${idx + 1}`}</text>
            {/* Skip bridge straight across */}
            <line
              x1={140 + lv.w / 2 + 4}
              y1={lv.downY + 19}
              x2={500 - lv.w / 2 - 8}
              y2={lv.upY + 19}
              stroke={step === 4 - idx ? C.adapterDark : C.adapter}
              strokeWidth={step === 4 - idx ? 3 : 1.8}
              strokeDasharray="6 4"
            />
            <polygon
              points={`${500 - lv.w / 2 - 2},${lv.upY + 19} ${500 - lv.w / 2 - 10},${lv.upY + 14} ${500 - lv.w / 2 - 10},${lv.upY + 24}`}
              fill={step === 4 - idx ? C.adapterDark : C.adapter}
            />
            <text x={320} y={lv.downY + 13} textAnchor="middle" fontSize={10} fontWeight={700} fill={C.adapterDark}>
              {`skip concat (${lv.label})`}
            </text>
          </g>
        )
      })}

      {/* Bottleneck */}
      <g>
        <rect x={255} y={194} width={130} height={42} rx={9} fill={C.weightDark} opacity={step === 2 ? 1 : 0.72} stroke={step === 2 ? C.hot : C.ink} strokeWidth={step === 2 ? 2.5 : 1.2} />
        <text x={320} y={219} textAnchor="middle" fontSize={11} fontWeight={800} fill="#ffffff">Mid Bottleneck Attn</text>
      </g>

      {/* Up blocks */}
      {[1, 0].map((idx) => {
        const lv = levels[idx]
        const active = step === 4 - idx || (idx === 0 && step >= 4)
        return (
          <g key={`u-${idx}`}>
            <rect x={500 - lv.w / 2} y={lv.upY} width={lv.w} height={38} rx={7} fill={C.act} opacity={active ? 1 : 0.65} stroke={active ? C.hot : C.actDark} strokeWidth={active ? 2.5 : 1.2} />
            <text x={500} y={lv.upY + 23} textAnchor="middle" fontSize={10.5} fontWeight={800} fill="#ffffff">{`Up ${2 - idx}`}</text>
          </g>
        )
      })}

      {/* Down/Up Spine Connectors */}
      <line x1={140} y1={94} x2={140} y2={118} stroke={C.muted} strokeWidth={2} />
      <line x1={140} y1={156} x2={255} y2={215} stroke={C.muted} strokeWidth={2} />
      <line x1={385} y1={215} x2={500} y2={156} stroke={C.muted} strokeWidth={2} />
      <line x1={500} y1={118} x2={500} y2={94} stroke={C.muted} strokeWidth={2} />

      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 46)}
      </text>
    </svg>
  )
}

/** Iterative Diffusion / Flow Matching schedule: z_T noise sharpening step-by-step into clean structure z_0 */
export function DenoisingLoopVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(300 / Math.max(0.25, speed))), 10, playing)
  const denoiseFrac = t / 9
  const sigma = (1 - denoiseFrac).toFixed(2)
  const stepNum = Math.max(1, 20 - Math.round(denoiseFrac * 19))
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Iterative Diffusion / Flow Denoising Schedule (t = T -&gt; 0)
      </text>

      {/* Sinusoidal wave box */}
      <rect x={44} y={56} width={220} height={86} rx={9} fill="var(--bg-app, #f3f1e2)" stroke={C.weightDark} strokeWidth={1.3} />
      <text x={154} y={76} textAnchor="middle" fontSize={11} fontWeight={700} fill={C.ink}>
        {`Step t = ${stepNum}/20 · sigma = ${sigma}`}
      </text>
      <path
        d={`M 60 112 Q 90 ${112 - 22 * (1 - denoiseFrac)} 120 112 T 180 112 T 246 112`}
        fill="none"
        stroke={C.vision}
        strokeWidth={2.5}
      />

      {/* CFG guidance meter */}
      <rect x={44} y={162} width={220} height={58} rx={9} fill="var(--bg-app, #f3f1e2)" stroke={C.adapterDark} strokeWidth={1.3} />
      <text x={154} y={182} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.adapterDark}>
        CFG Guidance: eps_uncond + w*(eps_cond - eps_uncond)
      </text>
      <rect x={64} y={194} width={180} height={12} rx={6} fill={C.empty} />
      <rect x={64} y={194} width={Math.max(14, 180 * denoiseFrac)} height={12} rx={6} fill={C.act} />

      <line x1={276} y1={138} x2={346} y2={138} stroke={C.hot} strokeWidth={2.5} />
      <polygon points="354,138 342,132 342,144" fill={C.hot} />

      {/* Latent image clearing 6x6 */}
      <text x={458} y={54} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.actDark}>
        Latent State z_t -&gt; z_0
      </text>
      {[0, 1, 2, 3, 4, 5].map(r =>
        [0, 1, 2, 3, 4, 5].map(c => {
          // Structured center emerges as noise decays
          const isCenter = r >= 1 && r <= 4 && c >= 1 && c <= 4
          const noise = Math.abs(hashVal(r, c + t, 13)) * (1 - denoiseFrac)
          const signal = isCenter ? denoiseFrac * 0.95 : denoiseFrac * 0.22
          const v = Math.min(1, noise + signal)
          return (
            <rect
              key={`${r}-${c}`}
              x={368 + c * 30}
              y={64 + r * 30}
              width={27}
              height={27}
              rx={4}
              fill={isCenter && denoiseFrac > 0.4 ? C.act : C.vision}
              opacity={0.22 + 0.78 * v}
              stroke={denoiseFrac > 0.85 && isCenter ? C.hot : 'none'}
              strokeWidth={1.4}
            />
          )
        })
      )}
      <text x={320} y={274} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 48)}
      </text>
    </svg>
  )
}

/** AdaLN-Zero / AdaGN modulation: timestep/cond vector produces gamma, beta, alpha modulating feature tensor */
export function AdaLnModVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(140, Math.round(420 / Math.max(0.25, speed))), 6, playing)
  const col = t % 5
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Adaptive Modulation (scale gamma, shift beta, gate alpha)
      </text>
      <rect x={44} y={84} width={120} height={82} rx={9} fill={C.adapter} opacity={0.85} />
      <text x={104} y={118} textAnchor="middle" fontSize={11.5} fontWeight={800} fill="#ffffff">t_emb / cond</text>
      <text x={104} y={136} textAnchor="middle" fontSize={10} fill="#ffffff">SiLU -&gt; Linear</text>

      {['gamma (scale)', 'beta (shift)', 'alpha (gate)'].map((lbl, idx) => (
        <g key={lbl}>
          <line x1={164} y1={125} x2={220} y2={76 + idx * 50} stroke={idx === col % 3 ? C.hot : C.muted} strokeWidth={idx === col % 3 ? 2.4 : 1.3} />
          <rect x={224} y={56 + idx * 50} width={128} height={36} rx={7} fill={C.agg} opacity={idx === col % 3 ? 1 : 0.65} stroke={idx === col % 3 ? C.hot : C.aggDark} strokeWidth={1.6} />
          <text x={288} y={78 + idx * 50} textAnchor="middle" fontSize={11} fontWeight={800} fill={C.ink}>{lbl}</text>
          <line x1={354} y1={74 + idx * 50} x2={410} y2={125} stroke={C.actDark} strokeWidth={1.5} />
        </g>
      ))}

      {[0, 1, 2, 3, 4].map(r =>
        [0, 1, 2, 3, 4].map(c => (
          <rect
            key={`${r}-${c}`}
            x={422 + c * 32}
            y={54 + r * 32}
            width={28}
            height={28}
            rx={4}
            fill={C.act}
            opacity={c <= col ? 0.92 : 0.35}
            stroke={c === col ? C.hot : 'none'}
            strokeWidth={2}
          />
        ))
      )}
      <text x={502} y={232} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.muted}>modulated h_out</text>
      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 48)}
      </text>
    </svg>
  )
}

/** Sliding 3x3 / 1D convolution receptive field kernel sweeping input tensor into output activation */
export function ConvScanVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(320 / Math.max(0.25, speed))), 9, playing)
  const kr = Math.floor(t / 3)
  const kc = t % 3
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Spatial / Temporal Convolution Kernel Sweep
      </text>

      {/* Input feature map 5x5 */}
      <text x={150} y={50} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.ink}>Input Map</text>
      {[0, 1, 2, 3, 4].map(r =>
        [0, 1, 2, 3, 4].map(c => {
          const inKernel = r >= kr && r < kr + 3 && c >= kc && c < kc + 3
          return (
            <rect
              key={`in-${r}-${c}`}
              x={80 + c * 28}
              y={60 + r * 28}
              width={25}
              height={25}
              rx={4}
              fill={inKernel ? C.vision : C.act}
              opacity={inKernel ? 0.95 : 0.45}
              stroke={inKernel ? C.hot : 'none'}
              strokeWidth={1.6}
            />
          )
        })
      )}
      {/* Kernel box */}
      <rect x={78 + kc * 28} y={58 + kr * 28} width={85} height={85} rx={6} fill="none" stroke={C.hot} strokeWidth={2.5} />

      <text x={282} y={136} textAnchor="middle" fontSize={18} fontWeight={800} fill={C.muted}>*</text>
      {/* Kernel weights */}
      <text x={338} y={76} textAnchor="middle" fontSize={11} fontWeight={800} fill={C.weightDark}>W_kernel</text>
      {[0, 1, 2].map(r =>
        [0, 1, 2].map(c => (
          <rect key={`k-${r}-${c}`} x={302 + c * 24} y={86 + r * 24} width={21} height={21} rx={3} fill={C.weight} opacity={0.85} />
        ))
      )}

      <line x1={392} y1={130} x2={446} y2={130} stroke={C.hot} strokeWidth={2.5} />
      <polygon points="454,130 442,124 442,136" fill={C.hot} />

      {/* Output map 3x3 */}
      <text x={516} y={70} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.actDark}>Output Features</text>
      {[0, 1, 2].map(r =>
        [0, 1, 2].map(c => {
          const idx = r * 3 + c
          const cur = idx === t
          const done = idx <= t
          return (
            <rect
              key={`out-${r}-${c}`}
              x={472 + c * 30}
              y={84 + r * 30}
              width={26}
              height={26}
              rx={4}
              fill={done ? C.act : C.empty}
              stroke={cur ? C.hot : C.actDark}
              strokeWidth={cur ? 2.4 : 0.8}
            />
          )
        })
      )}
      <text x={320} y={270} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 48)}
      </text>
    </svg>
  )
}

/** O(N) Selective State Space / Linear RNN recurrent state accumulator h_t */
export function SsmScanVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(380 / Math.max(0.25, speed))), 6, playing)
  const step = t % 5
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        O(N) Linear Recurrent State Scan: h_t = A_bar * h_{'{t-1}'} + B_bar * x_t
      </text>
      {[0, 1, 2, 3, 4].map(i => {
        const active = i === step
        const done = i < step
        const cx = 100 + i * 110
        return (
          <g key={i}>
            {/* Input token */}
            <rect x={cx - 26} y={178} width={52} height={30} rx={6} fill={C.act} opacity={active || done ? 0.92 : 0.4} />
            <text x={cx} y={197} textAnchor="middle" fontSize={10.5} fontWeight={800} fill="#ffffff">{`x_${i}`}</text>
            <line x1={cx} y1={176} x2={cx} y2={132} stroke={active ? C.hot : C.muted} strokeWidth={active ? 2.2 : 1.2} />
            {/* Hidden state block */}
            <rect x={cx - 32} y={78} width={64} height={50} rx={8} fill={active ? C.agg : done ? C.vision : C.empty} stroke={active ? C.hot : C.ink} strokeWidth={active ? 2.5 : 1.2} />
            <text x={cx} y={107} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={active || done ? '#ffffff' : C.muted}>{`h_${i}`}</text>
            {i < 4 && (
              <line x1={cx + 34} y1={103} x2={cx + 76} y2={103} stroke={i < step ? C.hot : C.muted} strokeWidth={i < step ? 2.4 : 1.4} />
            )}
          </g>
        )
      })}
      <text x={320} y={258} textAnchor="middle" fontSize={11} fill={C.muted}>
        {`Fixed-size memory state compressed step-by-step (no quadratic KV matrix) · ${shape.slice(0, 32)}`}
      </text>
    </svg>
  )
}

/** Audio waveform <-> time-frequency Mel spectrogram visual */
export function WaveformSpecVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(100, Math.round(280 / Math.max(0.25, speed))), 8, playing)
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Audio Waveform &amp; Time-Frequency Mel Spectrogram
      </text>
      {/* Waveform */}
      <rect x={44} y={64} width={220} height={150} rx={10} fill="var(--bg-app, #f3f1e2)" stroke={C.weightDark} strokeWidth={1.2} />
      <text x={154} y={84} textAnchor="middle" fontSize={11} fontWeight={700} fill={C.ink}>1D Pressure Waveform</text>
      {Array.from({ length: 18 }, (_, i) => {
        const amp = 10 + 46 * Math.abs(Math.sin((i + t) * 0.65))
        return <rect key={i} x={60 + i * 10.5} y={144 - amp / 2} width={6} height={amp} rx={3} fill={i % 8 === t ? C.hot : C.weight} />
      })}
      <line x1={276} y1={140} x2={336} y2={140} stroke={C.hot} strokeWidth={2.5} />
      <polygon points="344,140 332,134 332,146" fill={C.hot} />
      {/* Mel Spec heatmap */}
      <text x={476} y={56} textAnchor="middle" fontSize={11} fontWeight={800} fill={C.visionDark}>Mel Spectrogram / Harmonics</text>
      {Array.from({ length: 6 }, (_, f) =>
        Array.from({ length: 8 }, (_, frame) => {
          const v = Math.abs(hashVal(f, frame, 17))
          const active = frame === t
          return (
            <rect
              key={`${f}-${frame}`}
              x={364 + frame * 28}
              y={68 + f * 24}
              width={25}
              height={21}
              rx={3}
              fill={frame <= t ? C.vision : C.empty}
              opacity={frame <= t ? 0.35 + 0.65 * v : 1}
              stroke={active ? C.hot : 'none'}
              strokeWidth={2}
            />
          )
        })
      )}
      <text x={320} y={270} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 48)}
      </text>
    </svg>
  )
}

/** Residual Vector Quantization stacked coarse-to-fine codebooks */
export function RvqCodebookVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(140, Math.round(450 / Math.max(0.25, speed))), 4, playing)
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Multi-Level Residual Vector Quantization (Codebook Q_1 .. Q_4)
      </text>
      {[0, 1, 2, 3].map(level => {
        const active = level === t
        const done = level < t
        const y = 58 + level * 48
        const pick = (level * 2 + 1) % 6
        return (
          <g key={level}>
            <text x={118} y={y + 21} textAnchor="end" fontSize={11} fontWeight={active ? 800 : 600} fill={active ? C.ink : C.muted}>
              {`Codebook Q${level + 1}`}
            </text>
            {[0, 1, 2, 3, 4, 5].map(entry => {
              const hit = entry === pick && (done || active)
              return (
                <rect
                  key={entry}
                  x={136 + entry * 56}
                  y={y + 4}
                  width={48}
                  height={28}
                  rx={5}
                  fill={hit ? C.adapter : done || active ? C.weight : C.empty}
                  opacity={hit ? 1 : 0.55}
                  stroke={hit && active ? C.hot : 'none'}
                  strokeWidth={2}
                />
              )
            })}
            <text x={505} y={y + 22} fontSize={10.5} fontWeight={700} fill={active ? C.hot : C.muted}>
              {active ? '-> r = z - e_q' : done ? '-> quantized' : 'queued'}
            </text>
          </g>
        )
      })}
      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {`Sum of selected discrete vectors approximates z_q · ${shape.slice(0, 32)}`}
      </text>
    </svg>
  )
}

/** Graph Neural Network / Equivariant Message Passing */
export function GraphMessageVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(350 / Math.max(0.25, speed))), 8, playing)
  const prog = (t % 4) / 3
  const nodes = [
    { x: 160, y: 110, label: 'v0' },
    { x: 280, y: 66, label: 'v1' },
    { x: 320, y: 158, label: 'v2' },
    { x: 460, y: 92, label: 'v3' },
    { x: 480, y: 192, label: 'v4' },
  ]
  const edges = [
    [0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [2, 4], [3, 4],
  ]
  const target = t % nodes.length
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Graph Message Passing &amp; Neighborhood Aggregation
      </text>
      {edges.map(([a, b], i) => {
        const na = nodes[a]
        const nb = nodes[b]
        const hot = b === target || a === target
        const px = na.x + (nb.x - na.x) * prog
        const py = na.y + (nb.y - na.y) * prog
        return (
          <g key={i}>
            <line x1={na.x} y1={na.y} x2={nb.x} y2={nb.y} stroke={hot ? C.adapter : C.muted} strokeWidth={hot ? 2.4 : 1.3} opacity={hot ? 0.95 : 0.45} />
            {hot && <circle cx={px} cy={py} r={4.5} fill={C.hot} />}
          </g>
        )
      })}
      {nodes.map((nd, idx) => (
        <g key={nd.label}>
          <circle cx={nd.x} cy={nd.y} r={22} fill={idx === target ? C.act : C.weight} stroke={idx === target ? C.hot : C.ink} strokeWidth={idx === target ? 2.6 : 1.2} />
          <text x={nd.x} y={nd.y + 4} textAnchor="middle" fontSize={11.5} fontWeight={800} fill="#ffffff">{nd.label}</text>
        </g>
      ))}
      <text x={320} y={266} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {`Aggregating neighbor messages into node ${nodes[target].label} · ${shape.slice(0, 32)}`}
      </text>
    </svg>
  )
}

/** Tabular Decision Tree & Boosted Leaf Sum */
export function TreeEnsembleVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(150, Math.round(520 / Math.max(0.25, speed))), 4, playing)
  const rightPath = t % 2 === 1
  const leafDeltas = [0.21, -0.08, 0.44]
  const activeLeafIdx = rightPath ? 2 : t === 0 ? 0 : 1
  const baseScore = 0.42
  const runningScore = leafDeltas.slice(0, Math.min(leafDeltas.length, t + 1)).reduce((sum, d) => sum + d, baseScore)
  const barW = Math.max(12, Math.min(120, Math.round(runningScore * 120)))
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Tabular Split Routing &amp; Tree Ensemble Accumulation
      </text>
      {/* Root */}
      <line x1={230} y1={72} x2={150} y2={132} stroke={!rightPath ? C.hot : C.muted} strokeWidth={!rightPath ? 2.6 : 1.4} />
      <line x1={230} y1={72} x2={310} y2={132} stroke={rightPath ? C.hot : C.muted} strokeWidth={rightPath ? 2.6 : 1.4} />
      <rect x={165} y={48} width={130} height={32} rx={8} fill={C.weight} stroke={C.hot} strokeWidth={2} />
      <text x={230} y={68} textAnchor="middle" fontSize={11} fontWeight={800} fill="#ffffff">x[age] &lt;= 42.5</text>

      {/* Left/Right mid nodes */}
      <line x1={150} y1={148} x2={105} y2={206} stroke={!rightPath && t === 0 ? C.hot : C.muted} strokeWidth={!rightPath && t === 0 ? 2.5 : 1.2} />
      <line x1={150} y1={148} x2={195} y2={206} stroke={!rightPath && t === 2 ? C.hot : C.muted} strokeWidth={!rightPath && t === 2 ? 2.5 : 1.2} />
      <line x1={310} y1={150} x2={310} y2={196} stroke={rightPath ? C.hot : C.muted} strokeWidth={rightPath ? 2.5 : 1.2} />
      <rect x={95} y={120} width={110} height={30} rx={7} fill={!rightPath ? C.agg : C.empty} stroke={!rightPath ? C.hot : C.muted} strokeWidth={1.5} />
      <text x={150} y={139} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={!rightPath ? C.onAmber : C.ink}>x[inc] &lt;= 60k</text>

      <rect x={255} y={120} width={110} height={30} rx={7} fill={rightPath ? C.agg : C.empty} stroke={rightPath ? C.hot : C.muted} strokeWidth={1.5} />
      <text x={310} y={139} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={rightPath ? C.onAmber : C.ink}>x[score] &gt; 0.7</text>

      {[105, 195, 310].map((lx, idx) => (
        <g key={lx}>
          <rect x={lx - 32} y={196} width={64} height={28} rx={6} fill={idx === activeLeafIdx ? C.act : C.empty} stroke={C.actDark} strokeWidth={1.2} />
          <text x={lx} y={214} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={idx === activeLeafIdx ? '#fbfaf0' : C.ink}>{`leaf ${leafDeltas[idx] >= 0 ? `+${leafDeltas[idx].toFixed(2)}` : leafDeltas[idx].toFixed(2)}`}</text>
        </g>
      ))}

      {/* Sum card on right */}
      <rect x={420} y={66} width={176} height={154} rx={10} fill="var(--bg-app, #f3f1e2)" stroke={C.actDark} strokeWidth={1.4} />
      <text x={508} y={92} textAnchor="middle" fontSize={11.5} fontWeight={800} fill={C.ink}>{`Ensemble Tree #${t + 1}`}</text>
      <text x={508} y={120} textAnchor="middle" fontSize={10.5} fill={C.muted}>sum = base + Sum leaf_k</text>
      <rect x={448} y={138} width={120} height={16} rx={8} fill={C.empty} />
      <rect x={448} y={138} width={barW} height={16} rx={8} fill={C.act} />
      <text x={508} y={184} textAnchor="middle" fontSize={11} fontWeight={800} fill={C.actDark}>{`Score = ${runningScore.toFixed(2)}`}</text>
      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">{shape.slice(0, 48)}</text>
    </svg>
  )
}

/** World Dynamics Imagination / Robotics Action Chunk Horizon Rollout */
export function WorldRolloutVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(380 / Math.max(0.25, speed))), 5, playing)
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        Latent Trajectory Rollout &amp; Multi-Step Control Horizon
      </text>
      {[0, 1, 2, 3, 4].map(k => {
        const cx = 100 + k * 110
        const active = k === t
        const done = k < t
        return (
          <g key={k}>
            <rect x={cx - 34} y={76} width={68} height={54} rx={10} fill={active ? C.vision : done ? C.act : C.empty} stroke={active ? C.hot : C.ink} strokeWidth={active ? 2.5 : 1.2} />
            <text x={cx} y={107} textAnchor="middle" fontSize={12} fontWeight={800} fill={active || done ? '#ffffff' : C.muted}>{`z_{t+${k}}`}</text>
            <rect x={cx - 28} y={168} width={56} height={30} rx={6} fill={C.adapter} opacity={active || done ? 0.92 : 0.45} />
            <text x={cx} y={187} textAnchor="middle" fontSize={10.5} fontWeight={800} fill="#ffffff">{`a_{t+${k}}`}</text>
            <line x1={cx} y1={166} x2={cx} y2={132} stroke={active ? C.hot : C.muted} strokeWidth={1.6} />
            {k < 4 && (
              <line x1={cx + 36} y1={103} x2={cx + 74} y2={103} stroke={k < t ? C.hot : C.muted} strokeWidth={k < t ? 2.4 : 1.4} />
            )}
          </g>
        )
      })}
      <text x={320} y={262} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {`Horizon step t+${t} imagined in latent dynamics space · ${shape.slice(0, 32)}`}
      </text>
    </svg>
  )
}

/** 3D Spatial Ray Marching / Gaussian Splat Projection */
export function Spatial3DVisual({ title, shape, playing = true, speed = 1 }: {
  title: string
  shape: string
  playing?: boolean
  speed?: number
}) {
  const t = useSvgTick(Math.max(120, Math.round(350 / Math.max(0.25, speed))), 6, playing)
  const ray = t % 5
  return (
    <svg viewBox="0 0 640 300" className="tsv-svg" role="img" aria-label={title}>
      <text x={320} y={24} textAnchor="middle" fontSize={12.5} fontWeight={800} fill={C.ink}>
        3D Field / Gaussian Splat Differentiable Ray Projection
      </text>
      {/* Camera */}
      <polygon points="82,140 132,108 132,172" fill={C.weightDark} />
      <text x={106} y={194} textAnchor="middle" fontSize={10.5} fontWeight={700} fill={C.ink}>Camera</text>

      {/* Rays into 3D splats */}
      {[0, 1, 2, 3, 4].map(i => {
        const y2 = 72 + i * 36
        const active = i === ray
        return (
          <g key={i}>
            <line x1={134} y1={140} x2={410} y2={y2} stroke={active ? C.hot : C.muted} strokeWidth={active ? 2.5 : 1.1} opacity={active ? 1 : 0.45} />
            <ellipse cx={290 + (i % 2) * 38} cy={y2} rx={24} ry={12} fill={C.vision} opacity={active ? 0.92 : 0.45} stroke={active ? C.hot : 'none'} strokeWidth={2} />
            <rect x={436} y={y2 - 12} width={88} height={24} rx={5} fill={i <= ray ? C.act : C.empty} stroke={active ? C.hot : C.actDark} strokeWidth={1.3} />
            <text x={480} y={y2 + 4} textAnchor="middle" fontSize={10} fontWeight={700} fill={i <= ray ? '#ffffff' : C.muted}>{`pixel row ${i}`}</text>
          </g>
        )
      })}
      <text x={320} y={272} textAnchor="middle" fontSize={11} fill={C.muted} fontFamily="ui-monospace, Menlo, monospace">
        {shape.slice(0, 48)}
      </text>
    </svg>
  )
}
