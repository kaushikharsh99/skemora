#!/usr/bin/env node
/**
 * Builds the lightweight O(1) compact matcher (<45 kB raw) + lazy dynamic import index across all
 * 18 domain subfamily modules (`frontend/src/modular/subfamilies/<domain>/subfamilies.ts`),
 * eliminating the 694 kB eager JSON bundle from initial page load.
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import type { DomainFamilyId, SubfamilyCatalogEntry } from '../frontend/src/engine/domains/types'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')
const SUBFAM_ROOT = path.join(ROOT, 'frontend', 'src', 'modular', 'subfamilies')
const OUT_TS = path.join(SUBFAM_ROOT, 'index.generated.ts')

const DOMAIN_ORDER: DomainFamilyId[] = [
  'audio',
  'bio_omics',
  'biosignal',
  'classical_ml',
  'geospatial',
  'graph',
  'medical',
  'multimodal',
  'recommendation',
  'robotics_control',
  'science_physics',
  'spatial_3d',
  'tabular',
  'text',
  'time_series',
  'video',
  'vision',
  'world_models',
]

const STATUS_MAP: Record<string, string> = {
  verified_native: 'n',
  verified_template: 't',
  declarative_preview: 'd',
  supported: 's',
  partial: 'p',
  planned: 'x',
  optional: 'o',
}
const VALID_OP_KINDS = new Set([
  'io', 'embed', 'conv', 'attention', 'cross_attention', 'ssm', 'rnn', 'mlp', 'moe',
  'graph_mp', 'spectral', 'latent', 'sampler', 'renderer', 'memory', 'projector', 'pool', 'head',
  'spatial', 'field', 'tabular', 'tree', 'action', 'world',
])
const PRIO_LIST = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6'] as const

const DICT_TOKENS: Array<[string, string]> = [
  ['~0', 'ForConditionalGeneration'],
  ['~1', 'ForSequenceClassification'],
  ['~2', 'ForImageClassification'],
  ['~3', 'ForTokenClassification'],
  ['~4', 'ForQuestionAnswering'],
  ['~5', 'ForMaskedLM'],
  ['~6', 'ForCausalLM'],
  ['~7', 'Classification'],
  ['~8', 'Transformer'],
  ['~9', 'Generation'],
  ['~a', 'embeddings'],
  ['~b', 'attention'],
  ['~c', 'detection'],
  ['~d', 'segmentation'],
  ['~e', 'prediction'],
  ['~f', 'encoder'],
  ['~g', 'decoder'],
  ['~h', 'diffusion'],
  ['~i', 'forecast'],
  ['~j', 'layers'],
  ['~k', 'Model'],
  ['~l', 'Vision'],
  ['~m', 'Audio'],
  ['~n', 'Video'],
  ['~o', 'Block'],
  ['~p', 'Multimodal'],
  ['~q', 'image-'],
  ['~r', 'text-'],
  ['~s', 'feature-extraction'],
  ['~t', 'transformers'],
]

function compressStr(s: string): string {
  let out = s
  for (const [tok, lit] of DICT_TOKENS) {
    if (out.includes(lit)) out = out.split(lit).join(tok)
  }
  return out
}

async function main(): Promise<void> {
  const allEntries: SubfamilyCatalogEntry[] = []
  for (const dom of DOMAIN_ORDER) {
    const file = path.join(SUBFAM_ROOT, dom, 'subfamilies.ts')
    if (!fs.existsSync(file)) throw new Error(`Missing domain module: ${file}`)
    const mod = await import(pathToFileURL(file).href)
    const list: SubfamilyCatalogEntry[] = mod.SUBFAMILIES ?? mod.default ?? []
    if (!Array.isArray(list) || list.length === 0) throw new Error(`Empty subfamilies list in ${file}`)
    allEntries.push(...list)
  }

  const ids = new Set<string>()
  const seenModelTypes = new Map<string, string>()
  const seenDiffusersClasses = new Map<string, string>()
  for (const entry of allEntries) {
    if (ids.has(entry.id)) throw new Error(`Duplicate subfamily ID: ${entry.id}`)
    ids.add(entry.id)
    for (const mt of entry.modelTypes ?? []) {
      const key = mt.trim().toLowerCase()
      if (!key) continue
      const prev = seenModelTypes.get(key)
      if (prev && prev !== entry.id) {
        throw new Error(`Duplicate modelType '${mt}' across conflicting subfamilies: '${prev}' and '${entry.id}'`)
      }
      seenModelTypes.set(key, entry.id)
    }
    for (const dc of entry.diffusersClasses ?? []) {
      const key = dc.trim().toLowerCase()
      if (!key) continue
      const prev = seenDiffusersClasses.get(key)
      if (prev && prev !== entry.id) {
        throw new Error(`Duplicate diffusersClass '${dc}' across conflicting subfamilies: '${prev}' and '${entry.id}'`)
      }
      seenDiffusersClasses.set(key, entry.id)
    }
    for (const st of entry.stages ?? []) {
      if (!VALID_OP_KINDS.has(st.opKind)) {
        throw new Error(`Undeclared opKind '${st.opKind}' in ${entry.id}:${st.id}`)
      }
      for (const pat of st.tensorPatterns ?? []) {
        if (/^[A-Za-z0-9_.\-/]+$/.test(pat) && pat.includes('.')) {
          throw new Error(`Unescaped literal '.' in tensorPattern '${pat}' (${entry.id}:${st.id})`)
        }
      }
    }
  }

  const rows: string[] = []
  for (const s of allEntries) {
    const dIdx = DOMAIN_ORDER.indexOf(s.domainFamily)
    const shortId = s.id.startsWith(`${s.domainFamily}.`) ? s.id.slice(s.domainFamily.length + 1) : s.id
    const kws = (s.repoKeywords ?? []).filter(k => k.toLowerCase() !== shortId.toLowerCase())
    const cols = [
      shortId,
      dIdx.toString(36),
      STATUS_MAP[s.status ?? 'supported'] ?? 's',
      PRIO_LIST.indexOf(s.priority ?? 'P2').toString(),
      s.usesNativeTransformerRenderer ? '1' : '0',
      (s.modelTypes ?? []).join('|'),
      (s.architectures ?? []).join('|'),
      (s.diffusersClasses ?? []).join('|'),
      (s.libraryNames ?? []).join('|'),
      (s.pipelineTags ?? []).join('|'),
      (s.configKeys ?? []).join('|'),
      (s.tensorPatterns ?? []).join('|'),
      kws.join('|'),
    ]
    while (cols.length > 5 && cols[cols.length - 1] === '') cols.pop()
    rows.push(compressStr(cols.join('\t')))
  }

  const loaderEntries = DOMAIN_ORDER.map(
    d => `  ${d}: () => import('./${d}/subfamilies').then(m => m.SUBFAMILIES),`
  ).join('\n')

  const generated = `/* AUTO-GENERATED by scripts/build_subfamily_index.ts — DO NOT EDIT BY HAND */
import type { DomainFamilyId, SubfamilyCatalogEntry } from '../../engine/domains/types'

export const SUBFAMILY_DOMAIN_IDS: readonly DomainFamilyId[] = ${JSON.stringify(DOMAIN_ORDER)}

export const SUBFAMILY_DOMAIN_LOADERS: Record<DomainFamilyId, () => Promise<SubfamilyCatalogEntry[]>> = {
${loaderEntries}
}

const DICT: Array<[string, string]> = ${JSON.stringify(DICT_TOKENS)}
const ST_REV: Record<string, SubfamilyCatalogEntry['status']> = {
  n: 'verified_native',
  t: 'verified_template',
  d: 'declarative_preview',
  s: 'supported',
  p: 'partial',
  x: 'planned',
  o: 'optional',
}
const PR_REV: SubfamilyCatalogEntry['priority'][] = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']
const RAW_BLOB = ${JSON.stringify(rows.join('\n'))}

function expandStr(s: string): string {
  let out = s
  for (let i = DICT.length - 1; i >= 0; i--) {
    const [tok, lit] = DICT[i]
    if (out.includes(tok)) out = out.split(tok).join(lit)
  }
  return out
}

const sp = (v?: string): string[] | undefined => (v ? v.split('|').filter(Boolean) : undefined)

export function decodeCompactSubfamilies(): SubfamilyCatalogEntry[] {
  return expandStr(RAW_BLOB).split('\\n').map(line => {
    const c = line.split('\\t')
    const domainFamily = SUBFAMILY_DOMAIN_IDS[parseInt(c[1], 36)]
    const shortId = c[0]
    const modelTypes = sp(c[5])
    const extraKw = sp(c[12])
    const repoKeywords = extraKw
    return {
      id: shortId.includes('.') ? shortId : \`\${domainFamily}.\${shortId}\`,
      domainFamily,
      status: ST_REV[c[2]] ?? 'supported',
      priority: PR_REV[Number(c[3])] ?? 'P2',
      usesNativeTransformerRenderer: c[4] === '1',
      title: shortId.replace(/_/g, ' '),
      ...(modelTypes ? { modelTypes } : {}),
      ...(sp(c[6]) ? { architectures: sp(c[6]) } : {}),
      ...(sp(c[7]) ? { diffusersClasses: sp(c[7]) } : {}),
      ...(sp(c[8]) ? { libraryNames: sp(c[8]) } : {}),
      ...(sp(c[9]) ? { pipelineTags: sp(c[9]) } : {}),
      ...(sp(c[10]) ? { configKeys: sp(c[10]) } : {}),
      ...(sp(c[11]) ? { tensorPatterns: sp(c[11]) } : {}),
      ...(repoKeywords ? { repoKeywords } : {}),
    }
  })
}
`

  fs.writeFileSync(OUT_TS, generated, 'utf-8')
  const kb = (Buffer.byteLength(generated, 'utf-8') / 1024).toFixed(2)
  console.log(`Generated ${path.relative(ROOT, OUT_TS)} (${allEntries.length} subfamilies, ${kb} kB raw)`)
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
