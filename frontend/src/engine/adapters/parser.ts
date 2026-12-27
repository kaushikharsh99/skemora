/**
 * Parser for PEFT `adapter_config.json` (LoRA, DoRA, rsLoRA, IA3, OFT) plus
 * ControlNet / IP-Adapter side-branch configs and tensor-name fallbacks.
 */
import type { AdapterKind, ParsedAdapterConfig } from './types'

function toStringList(raw: unknown): string[] {
  if (Array.isArray(raw)) {
    return raw.map(v => String(v).trim()).filter(Boolean)
  }
  if (typeof raw === 'string' && raw.trim()) {
    return [raw.trim()]
  }
  return []
}

function toFiniteNumber(raw: unknown): number | null {
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw
  return null
}

function normalizeAdapterKind(raw: Record<string, any>, sourceLabel?: string | null): AdapterKind {
  const peft = String(raw.peft_type ?? raw.adapter_type ?? '').trim().toUpperCase()
  const label = String(sourceLabel ?? '').toLowerCase()
  if (raw.use_dora === true || peft === 'DORA') return 'dora'
  if (peft === 'IA3') return 'ia3'
  if (peft === 'OFT' || peft === 'BOFT') return 'oft'
  if (raw.use_rslora === true || peft === 'RSLORA') return 'rslora'
  if (peft === 'LORA' || peft === 'ADALORA' || peft === 'LYCORIS') return 'lora'
  if (peft === 'CONTROLNET' || raw.controlnet_conditioning_scale !== undefined || /controlnet/.test(label)) return 'controlnet'
  if (peft === 'IP_ADAPTER' || raw.image_projection_layers !== undefined || /ip[-_]?adapter/.test(label)) return 'ip_adapter'
  if (typeof raw.r === 'number' || raw.lora_alpha !== undefined) return 'lora'
  return 'unknown'
}

export function computeAdapterScaling(
  kind: AdapterKind,
  r: number | null,
  loraAlpha: number | null,
  useRsLora: boolean
): number | null {
  if (kind === 'ia3' || kind === 'oft' || kind === 'controlnet' || kind === 'ip_adapter') return null
  if (r == null || r <= 0 || loraAlpha == null) return null
  if (useRsLora || kind === 'rslora') {
    return Number((loraAlpha / Math.sqrt(r)).toFixed(6))
  }
  return Number((loraAlpha / r).toFixed(6))
}

/**
 * Parse a PEFT `adapter_config.json` (or ControlNet / IP-Adapter config object).
 */
export function parseAdapterConfig(
  raw: Record<string, any> | null | undefined,
  sourceLabel?: string | null
): ParsedAdapterConfig | null {
  if (!raw || typeof raw !== 'object') return null

  const useDora = Boolean(raw.use_dora)
  const useRsLora = Boolean(raw.use_rslora)
  const kind = normalizeAdapterKind(raw, sourceLabel)
  const peftType = String(raw.peft_type ?? kind.toUpperCase()).trim().toUpperCase() || kind.toUpperCase()

  const r = toFiniteNumber(raw.r ?? raw.rank)
  const loraAlpha = toFiniteNumber(raw.lora_alpha ?? raw.alpha)
  const loraDropout = toFiniteNumber(raw.lora_dropout ?? raw.dropout)
  const scaling = computeAdapterScaling(kind, r, loraAlpha, useRsLora)

  let targetModules: string[] = []
  let targetModulesRegex: string | null = null
  if (Array.isArray(raw.target_modules)) {
    targetModules = toStringList(raw.target_modules)
  } else if (typeof raw.target_modules === 'string' && raw.target_modules.trim()) {
    const tm = raw.target_modules.trim()
    if (tm === 'all-linear') {
      targetModules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
    } else if (/[\\^$|()[\]*+?{}]/.test(tm)) {
      targetModulesRegex = tm
    } else {
      targetModules = [tm]
    }
  }

  return {
    kind,
    peftType,
    baseModelNameOrPath:
      typeof raw.base_model_name_or_path === 'string' && raw.base_model_name_or_path.trim()
        ? raw.base_model_name_or_path.trim()
        : null,
    r,
    loraAlpha,
    loraDropout,
    scaling,
    useDora,
    useRsLora,
    targetModules,
    targetModulesRegex,
    modulesToSave: toStringList(raw.modules_to_save),
    feedforwardModules: toStringList(raw.feedforward_modules),
    biasMode: typeof raw.bias === 'string' ? raw.bias : null,
    fanInFanOut: Boolean(raw.fan_in_fan_out),
    taskType: typeof raw.task_type === 'string' ? raw.task_type : null,
    sourceLabel: sourceLabel ?? null,
  }
}

/**
 * Infer a minimal adapter config purely from tensor names when `adapter_config.json` is missing
 * (e.g. standalone Diffusers LoRA or ControlNet `.safetensors` files).
 */
export function inferAdapterConfigFromTensors(
  tensorNames: string[],
  sourceLabel?: string | null
): ParsedAdapterConfig | null {
  const loraNames = tensorNames.filter(n => /lora_A|lora_B|lora_down|lora_up|\.ia3_/i.test(n))
  const isControlNet = tensorNames.some(n => /^controlnet_|control_model\./i.test(n))
  const isIpAdapter = tensorNames.some(n => /ip_adapter|to_k_ip|to_v_ip/i.test(n))

  if (loraNames.length === 0 && !isControlNet && !isIpAdapter) return null

  if (isControlNet) {
    return parseAdapterConfig({ peft_type: 'CONTROLNET', target_modules: ['down_blocks', 'mid_block'] }, sourceLabel)
  }
  if (isIpAdapter) {
    return parseAdapterConfig({ peft_type: 'IP_ADAPTER', target_modules: ['to_k_ip', 'to_v_ip'] }, sourceLabel)
  }

  const targets = new Set<string>()
  for (const n of loraNames) {
    const m = n.match(/\.([A-Za-z0-9_]+)\.(?:lora_A|lora_B|lora_down|lora_up|ia3_l)\b/)
    if (m?.[1]) targets.add(m[1])
  }
  const hasDoraMag = tensorNames.some(n => /lora_magnitude_vector/i.test(n))
  const hasIa3 = tensorNames.some(n => /\.ia3_/i.test(n))
  return parseAdapterConfig(
    {
      peft_type: hasIa3 ? 'IA3' : hasDoraMag ? 'DORA' : 'LORA',
      use_dora: hasDoraMag,
      target_modules: Array.from(targets).sort(),
    },
    sourceLabel
  )
}
