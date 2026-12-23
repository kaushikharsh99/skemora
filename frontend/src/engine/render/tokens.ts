export const CANVAS = 'var(--bg-surface, #ffffff)'
export const OUTER_GRAY = 'var(--bg-surface-subtle, #d5d5d5)'
export const MID_GRAY = '#929292'
export const ATTN_DARK = '#5e5e5e'
export const INK = 'var(--text-main, #000000)'
export const PILL = 'var(--bg-surface, #ffffff)'
export const INSET_GRAY = 'var(--border-subtle, #cccccc)'

export const ACCENTS: Record<string, string> = {
  black: '#2d4a1d',
  coral: '#b36b58',
  green: '#3d6338',
  violet: '#5c6a8e',
  amber: '#9c6e20',
  teal: '#3b8c7a',
}
const ACCENT_ORDER = Object.values(ACCENTS)

const FAMILY_ACCENT: Record<string, string> = {
  gpt_oss: '#2d4a1d',
  deepseek_v3: ACCENTS.coral,
  llama: '#2d4a1d',
  mllama: ACCENTS.amber,
  gpt2: '#2d4a1d',
  qwen3: ACCENTS.green,
  qwen3_moe: ACCENTS.green,
  qwen2_5_vl: ACCENTS.green,
  qwen2_vl: ACCENTS.green,
  qwen3_vl: ACCENTS.green,
  qwen4: ACCENTS.coral,
  gemma3: ACCENTS.teal,
  gemma3_text: ACCENTS.teal,
  siglip: ACCENTS.teal,
  vit: ACCENTS.violet,
  dinov2: ACCENTS.green,
  clip: ACCENTS.violet,
  pixtral: ACCENTS.amber,
  mistral3: ACCENTS.amber,
  mistral: ACCENTS.amber,
  llava: ACCENTS.coral,
  internvl: ACCENTS.green,
  diffusers_pipeline: ACCENTS.teal,
  stable_diffusion: ACCENTS.teal,
  sdxl: ACCENTS.teal,
  flux: ACCENTS.violet,
}

export function accentFor(modelType: string): string {
  const mt = (modelType || '').toLowerCase()
  for (const [fam, col] of Object.entries(FAMILY_ACCENT)) {
    if (mt.includes(fam)) return col
  }
  let sum = 0
  for (let i = 0; i < mt.length; i++) sum += mt.charCodeAt(i)
  return ACCENT_ORDER[sum % ACCENT_ORDER.length]
}

function normalizeHex6(accent: string): string | null {
  const raw = accent.trim().replace(/^#/, '').toLowerCase()
  if (/^[0-9a-f]{6}$/.test(raw)) return raw
  if (/^[0-9a-f]{3}$/.test(raw)) return raw.split('').map(c => c + c).join('')
  return null
}

export function blockTint(accent: string): string {
  const a = normalizeHex6(accent)
  if (!a || a === '000000' || a === '0f172a' || a === '1e293b') {
    return '#e9e6d3'
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * 0.67 + 255 * 0.33))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export function pillTint(accent: string, weight: number, fallback = '#e9e6d3'): string {
  const a = normalizeHex6(accent)
  if (!a || a === '000000' || a === '0f172a' || a === '1e293b') {
    return fallback
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * weight + 255 * (1 - weight)))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export function accentOnDark(accent: string): string {
  const a = normalizeHex6(accent)
  if (!a || a === '000000' || a === '0f172a' || a === '1e293b') {
    return '#ffffff'
  }
  const ch = [0, 2, 4].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * 0.55 + 255 * 0.45))
  return '#' + ch.map(c => c.toString(16).padStart(2, '0')).join('')
}

export const FONT = 'Arial, "Helvetica Neue", "Liberation Sans", "DejaVu Sans", sans-serif'
export const MONO = '"Courier New", "Liberation Mono", "DejaVu Sans Mono", monospace'

export const ANIM_CSS = '@keyframes skemora-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }'

export function scopeId(accent: string): string {
  return `skemora-${accent.replace('#', '')}`
}

function rules(accent: string): string {
  const lineAccent = accent === '#000000' ? INK : accent
  return `
  text { font-family: ${FONT}; fill: ${INK}; }
  .mono { font-family: ${MONO}; }
  .accent { fill: light-dark(${lineAccent}, ${accentOnDark(lineAccent)}); }
  .white { fill: #ffffff; }
  .surface { fill: ${CANVAS}; }
  .pill { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .pill-norm { fill: var(--bg-surface-subtle, #e9e6d3); stroke: var(--text-subtle, #636d57); stroke-width: 1.5; }
  .pill-act { fill: light-dark(${pillTint(accent, 0.1, '#e4ede1')}, #1d261a); stroke: ${pillTint(accent, 0.58, '#5a6350')}; stroke-width: 1.5; }
  .pill-attn-core { fill: light-dark(#e4ede1, #1d2d1a); stroke: light-dark(#3d6338, #7aa874); stroke-width: 1.5; }
  .pill-rope { fill: var(--bg-app, #f3f1e2); stroke: var(--text-muted, #4a5340); stroke-width: 1.5; }
  .pill-adapter { fill: light-dark(#f4e6e2, #2e1d18); stroke: #b36b58; stroke-width: 1.5; }
  .pill-router { fill: light-dark(${pillTint(accent, 0.1, '#e9e6d3')}, #1d261a); stroke: ${lineAccent}; stroke-width: 1.5; }
  .brace { stroke: ${INK}; stroke-width: 2.2; fill: none; stroke-linecap: round; }
  .outer { fill: ${OUTER_GRAY}; stroke: ${INK}; stroke-width: 1.8; }
  .blockc { fill: light-dark(${blockTint(accent)}, #1d261a); stroke: ${INK}; stroke-width: 1.8; }
  .attnbox { fill: ${ATTN_DARK}; stroke: ${INK}; stroke-width: 1.8; }
  .inset { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 2.4; stroke-dasharray: 2 7; stroke-linecap: round; }
  .inset-accent { fill: ${CANVAS}; stroke: ${lineAccent}; stroke-width: 2.5; stroke-dasharray: 2 8; stroke-linecap: round; }
  .moepill { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 1.8; }
  .router { fill: ${ATTN_DARK}; stroke: ${lineAccent}; stroke-width: 2; }
  .visionbox { fill: #3b4766; stroke: ${INK}; stroke-width: 1.8; }
  .projectorbox { fill: light-dark(#f4e6e2, #2e1d18); stroke: light-dark(#b36b58, #8a5142); stroke-width: 1.6; }
  .fusionbox { fill: light-dark(#e0f0ec, #152b26); stroke: light-dark(#3b8c7a, #327566); stroke-width: 1.6; }
  .crossattnbox { fill: #1f5e50; stroke: ${INK}; stroke-width: 1.8; }
  .visionouter { fill: var(--bg-app, #f3f1e2); stroke: var(--border-strong, #b8baa8); stroke-width: 1.8; }
  .visionblockc { fill: light-dark(#e5e9f2, #1b222e); stroke: light-dark(#b4bcd0, #3b4766); stroke-width: 1.8; }
  .tagdark { fill: #000000; }
  .tagaccent { fill: ${accent}; }
  .flow { stroke: ${INK}; stroke-width: 2.5; fill: none; }
  .flow-dashed { stroke: ${lineAccent}; stroke-width: 2.5; stroke-dasharray: 6 5; fill: none; }
  .flowhead { fill: ${INK}; }
  .flowhead-accent { fill: ${lineAccent}; }
  .leader { stroke: ${INK}; stroke-width: 3; stroke-dasharray: 2 7; fill: none; stroke-linecap: round; }
  .leader-accent { stroke: ${lineAccent}; stroke-width: 4; stroke-dasharray: 2 8; fill: none; stroke-linecap: round; }
  .plusc { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .accent-dark { fill: ${accentOnDark(accent)}; }
`
}

export function stylesheet(accent: string): string {
  const sc = `#${scopeId(accent)}`
  const css = rules(accent)
  return css
    .split('\n')
    .map(line => {
      const trimmed = line.trim()
      if (trimmed && trimmed.includes('{') && !trimmed.startsWith('}') && !trimmed.startsWith('stroke') && !trimmed.startsWith('fill')) {
        return `  ${sc} ${trimmed}`
      }
      return line
    })
    .join('\n')
}
