import { OBSERVATORY_SURFACES, TENSOR_ROLES } from '../../styles/tokens'

export const CANVAS = 'var(--bg-surface, #FFFFFF)'
export const OUTER_GRAY = 'var(--bg-surface-subtle, #EFECE5)'
export const MID_GRAY = '#88909E'
export const ATTN_DARK = '#5E6574'
export const INK = 'var(--text-main, #14161A)'
export const PILL = 'var(--bg-surface, #FFFFFF)'
export const INSET_GRAY = 'var(--border-subtle, #DCD7CC)'

export const ACCENTS: Record<string, string> = {
  black: OBSERVATORY_SURFACES.inkPrimary.light,
  coral: TENSOR_ROLES.adapter.color.light,
  green: TENSOR_ROLES.weight.color.light.toLowerCase(),
  violet: TENSOR_ROLES.vision.color.light,
  amber: TENSOR_ROLES.agg.color.light,
  teal: TENSOR_ROLES.act.color.light,
}
const ACCENT_ORDER = Object.values(ACCENTS)

const FAMILY_ACCENT: Record<string, string> = {
  gpt_oss: OBSERVATORY_SURFACES.inkPrimary.light,
  deepseek_v3: ACCENTS.coral,
  llama: OBSERVATORY_SURFACES.inkPrimary.light,
  mllama: ACCENTS.amber,
  gpt2: OBSERVATORY_SURFACES.inkPrimary.light,
  qwen2: ACCENTS.green,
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

export function sanitizeHexAccent(accent: string, fallback = '#14161a'): string {
  const trimmed = String(accent ?? '').trim()
  if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) return trimmed.toLowerCase()
  return fallback
}

export function scopeId(accent: string): string {
  const safe = sanitizeHexAccent(accent).slice(1).replace(/[^A-Za-z0-9_-]/g, '')
  return `skemora-${safe}`
}

function rules(accent: string): string {
  const safeAccent = sanitizeHexAccent(accent)
  const lineAccent = safeAccent === '#000000' ? INK : safeAccent
  return `
  text { font-family: ${FONT}; fill: ${INK}; }
  .mono { font-family: ${MONO}; }
  .accent { fill: light-dark(${lineAccent}, ${accentOnDark(lineAccent)}); }
  .white { fill: #ffffff; }
  .surface { fill: ${CANVAS}; }
  .pill { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .pill-norm { fill: var(--bg-surface-subtle, #EFECE5); stroke: var(--text-subtle, #5E6574); stroke-width: 1.5; }
  .pill-act { fill: light-dark(${pillTint(safeAccent, 0.1, '#E6EEFC')}, #1B1F28); stroke: ${pillTint(safeAccent, 0.58, '#5B9AFF')}; stroke-width: 1.5; }
  .pill-attn-core { fill: light-dark(#E6EEFC, #131F33); stroke: light-dark(#1D5BD6, #5B9AFF); stroke-width: 1.5; }
  .pill-rope { fill: var(--bg-app, #F7F5F0); stroke: var(--text-muted, #434A58); stroke-width: 1.5; }
  .pill-adapter { fill: light-dark(#FCE7EC, #2A151B); stroke: light-dark(#BE123C, #FB7185); stroke-width: 1.5; }
  .pill-router { fill: light-dark(${pillTint(safeAccent, 0.1, '#EFECE5')}, #1B1F28); stroke: ${lineAccent}; stroke-width: 1.5; }
  .brace { stroke: ${INK}; stroke-width: 2.2; fill: none; stroke-linecap: round; }
  .outer { fill: ${OUTER_GRAY}; stroke: ${INK}; stroke-width: 1.8; }
  .blockc { fill: light-dark(${blockTint(safeAccent)}, #13161C); stroke: ${INK}; stroke-width: 1.8; }
  .attnbox { fill: ${ATTN_DARK}; stroke: ${INK}; stroke-width: 1.8; }
  .inset { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 2.4; stroke-dasharray: 2 7; stroke-linecap: round; }
  .inset-accent { fill: ${CANVAS}; stroke: ${lineAccent}; stroke-width: 2.5; stroke-dasharray: 2 8; stroke-linecap: round; }
  .moepill { fill: ${INSET_GRAY}; stroke: ${INK}; stroke-width: 1.8; }
  .router { fill: ${ATTN_DARK}; stroke: ${lineAccent}; stroke-width: 2; }
  .visionbox { fill: #491A94; stroke: ${INK}; stroke-width: 1.8; }
  .projectorbox { fill: light-dark(#FCE7EC, #2A151B); stroke: light-dark(#BE123C, #FB7185); stroke-width: 1.6; }
  .fusionbox { fill: light-dark(#E2F3F6, #0F282F); stroke: light-dark(#0B7285, #38D3E8); stroke-width: 1.6; }
  .crossattnbox { fill: #074C59; stroke: ${INK}; stroke-width: 1.8; }
  .visionouter { fill: var(--bg-app, #F7F5F0); stroke: var(--border-strong, #D0D7E2); stroke-width: 1.8; }
  .visionblockc { fill: light-dark(#EFE9FC, #1F1830); stroke: light-dark(#8B74B8, #A78BFA); stroke-width: 1.8; }
  .tagdark { fill: #000000; }
  .tagaccent { fill: ${safeAccent}; }
  .flow { stroke: ${INK}; stroke-width: 2.5; fill: none; }
  .flow-dashed { stroke: ${lineAccent}; stroke-width: 2.5; stroke-dasharray: 6 5; fill: none; }
  .flowhead { fill: ${INK}; }
  .flowhead-accent { fill: ${lineAccent}; }
  .leader { stroke: ${INK}; stroke-width: 3; stroke-dasharray: 2 7; fill: none; stroke-linecap: round; }
  .leader-accent { stroke: ${lineAccent}; stroke-width: 4; stroke-dasharray: 2 8; fill: none; stroke-linecap: round; }
  .plusc { fill: ${PILL}; stroke: ${INK}; stroke-width: 2.5; }
  .accent-dark { fill: ${accentOnDark(safeAccent)}; }
`
}

export function stylesheet(accent: string): string {
  const safeAccent = sanitizeHexAccent(accent)
  const sc = `#${scopeId(safeAccent)}`
  const css = rules(safeAccent)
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
