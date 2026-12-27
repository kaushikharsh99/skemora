/**
 * Bind parsed PEFT / ControlNet / IP-Adapter configurations onto base model tensors,
 * computing exact trainable parameter counts, target-module match rate, and warnings.
 */
import type { TensorInfo } from '../../graph/types'
import { isQuantAuxTensorName } from '../quantization/schemes'
import type { AdapterOverlaySummary, AdapterTargetBinding, ParsedAdapterConfig } from './types'

function numelOfShape(shape: number[] | null): number {
  if (!shape || shape.length === 0) return 0
  return shape.reduce((acc, d) => acc * (Number.isFinite(d) && d > 0 ? d : 0), 1)
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function compileTargetRegex(rawPattern: string): RegExp | null {
  try {
    return new RegExp(rawPattern)
  } catch {
    return null
  }
}

function extractLeafModuleName(tensorName: string): string {
  const withoutWeight = tensorName.replace(/\.(?:weight|bias|qweight|q_weight|W_q)$/, '')
  const parts = withoutWeight.split('.')
  return parts[parts.length - 1] ?? withoutWeight
}

function estimateAdapterParamsForTensor(
  config: ParsedAdapterConfig,
  shape: number[],
  moduleName: string,
  kind: 'target_module' | 'module_to_save' | 'side_branch'
): number {
  const baseCount = numelOfShape(shape)
  if (kind === 'module_to_save' || kind === 'side_branch') return baseCount
  if (shape.length < 2) return baseCount
  const [outDim, inDim] = shape
  const rank = config.r && config.r > 0 ? config.r : 0
  if (config.kind === 'ia3') {
    const isFf = config.feedforwardModules.some(m => moduleName === m || moduleName.endsWith(`.${m}`))
    return isFf ? inDim : outDim
  }
  if (config.kind === 'oft') {
    const blockCount = rank > 0 ? rank : 8
    const blockSize = Math.max(1, Math.ceil(outDim / blockCount))
    return blockCount * blockSize * blockSize
  }
  if (config.kind === 'lora' || config.kind === 'dora' || config.kind === 'rslora') {
    if (rank <= 0) return 0
    const loraAB = rank * (inDim + outDim)
    // DoRA adds a learnable magnitude vector `m` of shape [outDim]
    const doraMag = config.useDora || config.kind === 'dora' ? outDim : 0
    return loraAB + doraMag
  }
  return 0
}

/**
 * Overlay an adapter config onto a base model's tensor list.
 * Never fabricates unmatched matches — missing targets are surfaced explicitly in `unmatchedTargets` and `warnings`.
 */
export function bindAdapterToTensors(
  config: ParsedAdapterConfig,
  baseTensors: TensorInfo[],
  options?: { baseTotalParams?: number | null; adapterTensors?: TensorInfo[] }
): AdapterOverlaySummary {
  const weightTensors = baseTensors.filter(
    t =>
      t.category !== 'quant_scale' &&
      !isQuantAuxTensorName(t.name) &&
      (t.name.endsWith('.weight') || t.name.endsWith('.qweight') || t.name.endsWith('.q_weight') || t.name.endsWith('.W_q'))
  )

  const bindings: AdapterTargetBinding[] = []
  const matchedSet = new Set<string>()
  const unmatchedTargets: string[] = []
  const warnings: string[] = []
  const layersSet = new Set<number>()

  const regex = config.targetModulesRegex ? compileTargetRegex(config.targetModulesRegex) : null
  if (config.targetModulesRegex && !regex) {
    warnings.push(`Invalid target_modules regex '${config.targetModulesRegex}'`)
  }

  // Exact trainable count from actual adapter tensor shapes when local/HF adapter shard headers exist
  const exactAdapterParams =
    options?.adapterTensors && options.adapterTensors.length > 0
      ? options.adapterTensors.reduce((sum, t) => sum + (t.numel ?? numelOfShape(t.shape)), 0)
      : null

  for (const target of config.targetModules) {
    const segRe = new RegExp(`(?:^|\\.)${escapeRegExp(target)}\\.(?:weight|qweight|q_weight|W_q)$`)
    let hitAny = false
    for (const t of weightTensors) {
      const moduleName = extractLeafModuleName(t.name)
      if (!segRe.test(t.name) && moduleName !== target) continue
      hitAny = true
      matchedSet.add(target)
      const shape = t.shape ?? []
      if (t.layer !== null && t.layer !== undefined) layersSet.add(t.layer)
      bindings.push({
        baseTensorName: t.name,
        moduleName,
        layer: t.layer,
        shape,
        kind: 'target_module',
        adapterParams: estimateAdapterParamsForTensor(config, shape, moduleName, 'target_module'),
        baseParams: t.numel ?? numelOfShape(shape),
      })
    }
    if (!hitAny) unmatchedTargets.push(target)
  }

  if (regex) {
    let hitAny = false
    for (const t of weightTensors) {
      const withoutWeight = t.name.replace(/\.(?:weight|qweight|q_weight|W_q)$/, '')
      if (!regex.test(withoutWeight)) continue
      if (bindings.some(b => b.baseTensorName === t.name)) continue
      hitAny = true
      const moduleName = extractLeafModuleName(t.name)
      matchedSet.add(moduleName)
      const shape = t.shape ?? []
      if (t.layer !== null && t.layer !== undefined) layersSet.add(t.layer)
      bindings.push({
        baseTensorName: t.name,
        moduleName,
        layer: t.layer,
        shape,
        kind: 'target_module',
        adapterParams: estimateAdapterParamsForTensor(config, shape, moduleName, 'target_module'),
        baseParams: t.numel ?? numelOfShape(shape),
      })
    }
    if (!hitAny) {
      unmatchedTargets.push(config.targetModulesRegex!)
    }
  }

  for (const modToSave of config.modulesToSave) {
    const segRe = new RegExp(`(?:^|\\.)${escapeRegExp(modToSave)}(?:\\.(?:weight|bias))?$`)
    for (const t of weightTensors) {
      if (!segRe.test(t.name)) continue
      if (bindings.some(b => b.baseTensorName === t.name)) continue
      const moduleName = extractLeafModuleName(t.name)
      const shape = t.shape ?? []
      if (t.layer !== null && t.layer !== undefined) layersSet.add(t.layer)
      bindings.push({
        baseTensorName: t.name,
        moduleName,
        layer: t.layer,
        shape,
        kind: 'module_to_save',
        adapterParams: estimateAdapterParamsForTensor(config, shape, moduleName, 'module_to_save'),
        baseParams: t.numel ?? numelOfShape(shape),
      })
    }
  }

  if (unmatchedTargets.length > 0) {
    warnings.push(
      `Unmatched target module(s) not found in base checkpoint: ${unmatchedTargets.join(', ')}`
    )
  }
  if ((config.kind === 'lora' || config.kind === 'dora' || config.kind === 'rslora') && (!config.r || config.r <= 0)) {
    warnings.push('Adapter rank `r` is missing or <= 0; trainable LoRA param counts cannot be estimated from config alone.')
  }
  if (config.useRsLora && config.loraAlpha != null && config.r != null && config.r > 0) {
    warnings.push(`rsLoRA active: scaling uses alpha / sqrt(r) = ${config.scaling}`)
  }

  const requestedCount = config.targetModules.length + (config.targetModulesRegex ? 1 : 0)
  const matchedTargetCount = requestedCount - unmatchedTargets.length
  const matchRate = requestedCount > 0 ? Number((matchedTargetCount / requestedCount).toFixed(4)) : 1

  const estimatedTrainable = bindings.reduce((sum, b) => sum + b.adapterParams, 0)
  const trainableParams = exactAdapterParams !== null && exactAdapterParams > 0 ? exactAdapterParams : estimatedTrainable
  const inferredBaseParams = weightTensors.reduce((sum, t) => sum + (t.numel ?? numelOfShape(t.shape)), 0)
  const baseParams =
    options?.baseTotalParams && options.baseTotalParams > 0
      ? options.baseTotalParams
      : inferredBaseParams
  const denom = baseParams + trainableParams
  const trainablePct = denom > 0 ? Number(((trainableParams / denom) * 100).toFixed(4)) : 0

  return {
    config,
    bindings,
    matchedModules: Array.from(matchedSet).sort(),
    unmatchedTargets,
    matchRate,
    trainableParams,
    baseParams,
    trainablePct,
    warnings,
    layersTouched: Array.from(layersSet).sort((a, b) => a - b),
  }
}
