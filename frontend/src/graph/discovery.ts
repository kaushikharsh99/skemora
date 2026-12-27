/**
 * Multi-container Hugging Face repo file discovery.
 * Identifies root configs, Diffusers `model_index.json` pipelines, component sub-configs,
 * and deduplicated canonical SafeTensors index/single files across root and subfolders.
 */

export interface RepoTreeEntry {
  path: string
  type?: string
  size?: number
}

export interface DiscoveredWeightSource {
  /** Component prefix ending in '.' when from a subfolder (e.g. 'unet.'), or '' for root. */
  componentPrefix: string
  componentName: string
  kind: 'index' | 'single'
  path: string
}

export interface AlternateWeightSource {
  format: 'gguf' | 'onnx' | 'coreml' | 'pytorch'
  componentName: string
  path: string
}

export interface RepoDiscoveryPlan {
  hasRootConfig: boolean
  modelIndexPath: string | null
  modulesJsonPath: string | null
  adapterConfigPath: string | null
  openClipConfigPath: string | null
  componentConfigPaths: Record<string, string>
  weightSources: DiscoveredWeightSource[]
  alternateWeightSources?: AlternateWeightSource[]
  adapterSources?: string[]
}

const SKIPPED_DIFFUSERS_COMPONENTS = new Set([
  'scheduler',
  'tokenizer',
  'tokenizer_2',
  'tokenizer_3',
  'feature_extractor',
  'image_processor',
  'processor',
])

const SKIPPED_FOLDER_PREFIXES = ['onnx/', 'openvino/', 'coreml/', 'flax/', 'tf/', '.git/']

const VARIANT_FILE_RE = /(?:^|[._-])(fp16|bf16|fp8|int8|int4|non_ema|ema)\.safetensors$/i

function isCanonicalSafeTensorsFilename(filename: string): boolean {
  if (!filename.endsWith('.safetensors') && !filename.endsWith('.safetensors.index.json')) return false
  if (SKIPPED_FOLDER_PREFIXES.some(pfx => filename.startsWith(pfx))) return false
  return true
}

function chooseBestInGroup(candidates: string[]): DiscoveredWeightSource | null {
  const indexes = candidates.filter(p => p.endsWith('.safetensors.index.json'))
  if (indexes.length > 0) {
    const preferred =
      indexes.find(p => p.endsWith('/model.safetensors.index.json') || p === 'model.safetensors.index.json') ??
      indexes.find(p => p.endsWith('/diffusion_pytorch_model.safetensors.index.json')) ??
      indexes[0]
    const slash = preferred.lastIndexOf('/')
    const comp = slash >= 0 ? preferred.slice(0, slash) : ''
    return {
      componentPrefix: comp ? `${comp.replace(/\//g, '.')}.` : '',
      componentName: comp || 'root',
      kind: 'index',
      path: preferred,
    }
  }

  const singles = candidates.filter(p => p.endsWith('.safetensors') && !/-\d+-of-\d+\.safetensors$/.test(p))
  if (singles.length === 0) return null

  const nonVariant = singles.filter(p => !VARIANT_FILE_RE.test(p.split('/').pop() || p))
  const pool = nonVariant.length > 0 ? nonVariant : singles
  const preferred =
    pool.find(p => p === 'model.safetensors' || p.endsWith('/model.safetensors')) ??
    pool.find(p => p.endsWith('/diffusion_pytorch_model.safetensors')) ??
    pool.find(p => !/lora/i.test(p)) ??
    pool[0]
  if (!preferred) return null

  const slash = preferred.lastIndexOf('/')
  const comp = slash >= 0 ? preferred.slice(0, slash) : ''
  return {
    componentPrefix: comp ? `${comp.replace(/\//g, '.')}.` : '',
    componentName: comp || 'root',
    kind: 'single',
    path: preferred,
  }
}

/**
 * Derive a non-duplicating weight + config discovery plan from an HF repo tree and optional `model_index.json`.
 */
export function buildRepoDiscoveryPlan(
  entries: RepoTreeEntry[],
  modelIndexJson?: Record<string, any> | null
): RepoDiscoveryPlan {
  const filePaths = new Set(entries.filter(e => !e.type || e.type === 'file' || e.type === 'blob').map(e => e.path))
  const hasRootConfig = filePaths.has('config.json')
  const modelIndexPath = filePaths.has('model_index.json') ? 'model_index.json' : null
  const modulesJsonPath = filePaths.has('modules.json') ? 'modules.json' : null
  const adapterConfigPath = filePaths.has('adapter_config.json') ? 'adapter_config.json' : null
  const openClipConfigPath = filePaths.has('open_clip_config.json') ? 'open_clip_config.json' : null

  const declaredDiffusersComps = new Set<string>()
  if (modelIndexJson && typeof modelIndexJson === 'object') {
    for (const [k, v] of Object.entries(modelIndexJson)) {
      if (k.startsWith('_') || SKIPPED_DIFFUSERS_COMPONENTS.has(k)) continue
      if (Array.isArray(v) && v.length >= 2) {
        declaredDiffusersComps.add(k)
      }
    }
  }

  const componentConfigPaths: Record<string, string> = {}
  for (const p of filePaths) {
    if (!p.endsWith('/config.json')) continue
    const comp = p.slice(0, -'/config.json'.length)
    if (!comp.includes('/')) {
      if (declaredDiffusersComps.size === 0 || declaredDiffusersComps.has(comp)) {
        componentConfigPaths[comp] = p
      }
    }
  }

  // Group candidate safetensors/index files by top-level component folder ('' = root)
  const byDir = new Map<string, string[]>()
  for (const p of filePaths) {
    if (!isCanonicalSafeTensorsFilename(p)) continue
    const slash = p.indexOf('/')
    const topDir = slash >= 0 ? p.slice(0, slash) : ''
    // Only descend 1 level cleanly so stray nested duplicates aren't accidentally mixed unless identical folder
    const dir = p.includes('/') ? p.slice(0, p.lastIndexOf('/')) : ''
    if (SKIPPED_DIFFUSERS_COMPONENTS.has(topDir)) continue
    if (declaredDiffusersComps.size > 0 && dir !== '' && !declaredDiffusersComps.has(topDir)) {
      continue
    }
    const list = byDir.get(dir) ?? []
    list.push(p)
    byDir.set(dir, list)
  }

  const weightSources: DiscoveredWeightSource[] = []
  const hasSubfolderSources = Array.from(byDir.keys()).some(d => d !== '')

  for (const [dir, candidates] of Array.from(byDir.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
    // In Diffusers pipelines (`model_index.json`), skip root single-file monolithic dumps when subfolder components exist
    if (dir === '' && hasSubfolderSources && (modelIndexPath !== null || declaredDiffusersComps.size > 0)) {
      continue
    }
    const picked = chooseBestInGroup(candidates)
    if (picked) {
      weightSources.push(picked)
    }
  }

  // Surface non-SafeTensors alternate format artifacts without double-counting mirror weights
  const alternateWeightSources: AlternateWeightSource[] = []
  const adapterSources: string[] = []
  for (const p of Array.from(filePaths).sort()) {
    if (p.startsWith('.git/')) continue
    const low = p.toLowerCase()
    if (low.endsWith('.safetensors') && /(?:lora|adapter_model|dora|controlnet|ip[-_]?adapter)/i.test(low)) {
      adapterSources.push(p)
    }
    const slash = p.indexOf('/')
    const comp = slash >= 0 ? p.slice(0, slash) : 'root'
    if (low.endsWith('.gguf')) {
      alternateWeightSources.push({ format: 'gguf', componentName: comp, path: p })
    } else if (low.endsWith('.onnx')) {
      alternateWeightSources.push({ format: 'onnx', componentName: comp, path: p })
    } else if (low.endsWith('.mlmodel') || (low.startsWith('coreml/') && low.endsWith('manifest.json'))) {
      alternateWeightSources.push({ format: 'coreml', componentName: comp, path: p })
    } else if (low.endsWith('.pt') || low.endsWith('.pth') || low.endsWith('.bin')) {
      if (!low.includes('optimizer') && !low.includes('scheduler') && !low.includes('training_args')) {
        alternateWeightSources.push({ format: 'pytorch', componentName: comp, path: p })
      }
    }
  }

  return {
    hasRootConfig,
    modelIndexPath,
    modulesJsonPath,
    adapterConfigPath,
    openClipConfigPath,
    componentConfigPaths,
    weightSources,
    ...(alternateWeightSources.length > 0 ? { alternateWeightSources } : {}),
    ...(adapterSources.length > 0 ? { adapterSources } : {}),
  }
}
