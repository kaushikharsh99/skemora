/**
 * Lazy Domain Sub-Family Registry (`src/modular/subfamilies/registry.ts`).
 *
 * Serves the lightweight compact matcher synchronously while lazy-loading full domain
 * chunks (`stages[]`, `subModules`, `shapeExpr`, `formula`, `subSteps`) per domain on demand.
 */
import type { DomainFamilyId, SubfamilyCatalogEntry } from '../../engine/domains/types'
import {
  decodeCompactSubfamilies,
  SUBFAMILY_DOMAIN_IDS,
  SUBFAMILY_DOMAIN_LOADERS,
} from './index.generated'

let COMPACT_LIST: SubfamilyCatalogEntry[] | null = null
const RICH_BY_ID = new Map<string, SubfamilyCatalogEntry>()
const DOMAIN_PROMISES = new Map<DomainFamilyId, Promise<SubfamilyCatalogEntry[]>>()
let MERGED_CACHE: SubfamilyCatalogEntry[] | null = null

function getCompactList(): SubfamilyCatalogEntry[] {
  if (!COMPACT_LIST) {
    COMPACT_LIST = decodeCompactSubfamilies()
  }
  return COMPACT_LIST
}

export function getAllCatalogSubfamilies(): readonly SubfamilyCatalogEntry[] {
  if (!MERGED_CACHE) {
    MERGED_CACHE = getCompactList().map(entry => RICH_BY_ID.get(entry.id) ?? entry)
  }
  return MERGED_CACHE
}

export function getCatalogSubfamilyById(id: string): SubfamilyCatalogEntry | undefined {
  return RICH_BY_ID.get(id) ?? getCompactList().find(e => e.id === id)
}

export async function loadDomainSubfamilies(domain: DomainFamilyId): Promise<SubfamilyCatalogEntry[]> {
  let promise = DOMAIN_PROMISES.get(domain)
  if (!promise) {
    const loader = SUBFAMILY_DOMAIN_LOADERS[domain]
    if (!loader) return []
    promise = loader()
      .then(entries => {
        for (const entry of entries) {
          RICH_BY_ID.set(entry.id, entry)
        }
        MERGED_CACHE = null
        return entries
      })
      .catch(err => {
        DOMAIN_PROMISES.delete(domain)
        throw err
      })
    DOMAIN_PROMISES.set(domain, promise)
  }
  return promise
}

export async function preloadAllSubfamilies(): Promise<void> {
  await Promise.all(SUBFAMILY_DOMAIN_IDS.map(d => loadDomainSubfamilies(d)))
}

/**
 * Infers candidate domain family(s) synchronously from compact index and preloads their
 * rich chunks asynchronously so `compileModelScene(evidence)` has 100% rich `stages[]`.
 */
export async function preloadSubfamiliesForEvidence(params: {
  repoId: string
  rawConfig?: Record<string, any> | null
  subConfigs?: Record<string, Record<string, any>>
  modelIndex?: Record<string, any> | null
  modulesJson?: Array<Record<string, any>> | null
  weightMap?: Record<string, string>
  pipelineTag?: string | null
  libraryName?: string | null
}): Promise<void> {
  const domainsToLoad = new Set<DomainFamilyId>()
  const cfg = params.rawConfig ?? params.subConfigs?.transformer ?? params.subConfigs?.text_config ?? {}
  const mt = String(cfg?.model_type ?? '').toLowerCase()
  const archs = Array.isArray(cfg?.architectures) ? cfg.architectures.map((a: unknown) => String(a).toLowerCase()) : []
  const diffCls = String(params.modelIndex?._class_name ?? cfg?._class_name ?? '').toLowerCase()
  const pipe = String(params.pipelineTag ?? '').toLowerCase()
  const lib = String(params.libraryName ?? '').toLowerCase()
  const lowId = params.repoId.toLowerCase()

  if (cfg?.vision_config && (cfg?.text_config || cfg?.hidden_size)) domainsToLoad.add('multimodal')
  if (params.modelIndex || Object.keys(params.subConfigs ?? {}).some(k => k === 'transformer' || k === 'unet' || k === 'vae')) {
    domainsToLoad.add('vision')
    domainsToLoad.add('video')
    domainsToLoad.add('audio')
  }

  for (const entry of getCompactList()) {
    if (mt && entry.modelTypes?.some(m => m.toLowerCase() === mt)) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (archs.length && entry.architectures?.some(a => archs.includes(a.toLowerCase()))) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (diffCls && entry.diffusersClasses?.some(d => d.toLowerCase() === diffCls)) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (pipe && entry.pipelineTags?.some(p => p.toLowerCase() === pipe)) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (lib && entry.libraryNames?.some(l => l.toLowerCase() === lib)) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (entry.configKeys?.length && entry.configKeys.some(k => k in cfg)) {
      domainsToLoad.add(entry.domainFamily)
    }
    if (
      entry.repoKeywords?.some(k => {
        const kw = k.toLowerCase()
        if (kw.length <= 4) {
          return new RegExp(`(?:^|[^a-z0-9])${kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}(?:$|[^a-z0-9])`).test(lowId)
        }
        return lowId.includes(kw)
      })
    ) {
      domainsToLoad.add(entry.domainFamily)
    }
  }

  // Fallback safe load if nothing matched compact keys yet (e.g. SafeTensors-only unknown repo)
  if (domainsToLoad.size === 0) {
    const tKeys = Object.keys(params.weightMap ?? {}).slice(0, 64).join(' ').toLowerCase()
    if (/down_blocks|up_blocks|transformer_blocks|double_blocks/.test(tKeys)) domainsToLoad.add('vision')
    else if (/vocos|codebook|quantizer|feature_extractor|dvae/.test(tKeys)) domainsToLoad.add('audio')
    else if (/visual|vision_tower/.test(tKeys)) domainsToLoad.add('multimodal')
    else domainsToLoad.add('text')
  }

  await Promise.all(Array.from(domainsToLoad).map(d => loadDomainSubfamilies(d)))
}
