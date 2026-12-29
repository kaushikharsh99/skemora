#!/usr/bin/env node
/**
 * Bundle-size reporter and PR diff checker for `frontend/dist/assets`.
 *
 * Usage:
 *   node scripts/bundle_size_report.mjs                     # compare vs tests/bundle-baseline.json
 *   node scripts/bundle_size_report.mjs --write-baseline    # update tests/bundle-baseline.json
 *   node scripts/bundle_size_report.mjs --base path.json    # compare against custom baseline JSON
 *   node scripts/bundle_size_report.mjs --max-chunk-kb 750  # fail if any JS chunk exceeds limit
 */
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..')
const DIST_ASSETS = path.join(ROOT, 'frontend', 'dist', 'assets')
const DEFAULT_BASELINE = path.join(ROOT, 'tests', 'bundle-baseline.json')

const args = process.argv.slice(2)
const writeBaseline = args.includes('--write-baseline')
const baseIdx = args.indexOf('--base')
const baselinePath = baseIdx >= 0 && args[baseIdx + 1] ? path.resolve(args[baseIdx + 1]) : DEFAULT_BASELINE
const maxIdx = args.indexOf('--max-chunk-kb')
const maxChunkKb = maxIdx >= 0 && args[maxIdx + 1] ? Number(args[maxIdx + 1]) : 750

if (!fs.existsSync(DIST_ASSETS)) {
  console.error(`ERROR: Missing dist assets directory: ${DIST_ASSETS}`)
  console.error('Run `npm run build` first.')
  process.exit(1)
}

function stableKey(filename) {
  // Strip Vite content hash (e.g. index-ClxiYr_h.js -> index.js) so diffs match across builds.
  return filename.replace(/-[A-Za-z0-9_-]{8}\.(js|css)$/, '.$1')
}

function scanAssets() {
  const entries = {}
  let totalRaw = 0
  let totalGzip = 0
  const violations = []

  const files = fs.readdirSync(DIST_ASSETS).filter(f => f.endsWith('.js') || f.endsWith('.css')).sort()
  for (const file of files) {
    const buf = fs.readFileSync(path.join(DIST_ASSETS, file))
    const raw = buf.length
    const gzip = zlib.gzipSync(buf).length
    const rawKey = stableKey(file)
    // Deduplicate colliding hashed names (e.g. subfamilies-*.js) deterministically.
    const key = entries[rawKey] ? file.replace(/\.([a-z]+)$/, '.$1') : rawKey
    entries[key] = { raw, gzip, ext: path.extname(file).slice(1) }
    totalRaw += raw
    totalGzip += gzip
    if (file.endsWith('.js') && raw > maxChunkKb * 1024) {
      violations.push(`${file} (${(raw / 1024).toFixed(2)} kB > ${maxChunkKb} kB)`)
    }
  }

  return { generatedAt: new Date().toISOString(), totalRaw, totalGzip, entries, violations }
}

function fmtKb(bytes) {
  return `${(bytes / 1024).toFixed(2)} kB`
}

function fmtDelta(cur, prev) {
  if (prev == null) return 'new'
  const diff = cur - prev
  if (diff === 0) return '0.00 kB'
  const sign = diff > 0 ? '+' : ''
  const pct = prev > 0 ? ` (${sign}${((diff / prev) * 100).toFixed(1)}%)` : ''
  return `${sign}${(diff / 1024).toFixed(2)} kB${pct}`
}

const current = scanAssets()

if (writeBaseline) {
  fs.mkdirSync(path.dirname(baselinePath), { recursive: true })
  const payload = {
    totalRaw: current.totalRaw,
    totalGzip: current.totalGzip,
    entries: current.entries,
  }
  fs.writeFileSync(baselinePath, JSON.stringify(payload, null, 2) + '\n', 'utf8')
  console.log(`Wrote bundle baseline to ${path.relative(ROOT, baselinePath)} (${fmtKb(current.totalRaw)} raw / ${fmtKb(current.totalGzip)} gzip)`)
}

let baseline = null
if (fs.existsSync(baselinePath)) {
  baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'))
}

const lines = []
lines.push('## Bundle Size Report')
lines.push('')
lines.push('| Metric | Current | Baseline | Delta |')
lines.push('| --- | ---: | ---: | ---: |')
lines.push(`| Total Raw | ${fmtKb(current.totalRaw)} | ${baseline ? fmtKb(baseline.totalRaw) : '-'} | ${baseline ? fmtDelta(current.totalRaw, baseline.totalRaw) : '-'} |`)
lines.push(`| Total Gzip | ${fmtKb(current.totalGzip)} | ${baseline ? fmtKb(baseline.totalGzip) : '-'} | ${baseline ? fmtDelta(current.totalGzip, baseline.totalGzip) : '-'} |`)
lines.push('')

const sorted = Object.entries(current.entries).sort((a, b) => b[1].raw - a[1].raw)
const focus = sorted.filter(([k, v]) => {
  const prev = baseline?.entries?.[k]
  const changed = prev ? Math.abs(v.raw - prev.raw) >= 512 : Boolean(baseline)
  return changed || v.raw >= 50 * 1024
}).slice(0, 20)

if (focus.length > 0) {
  lines.push('| Asset | Raw | Gzip | Raw Delta |')
  lines.push('| --- | ---: | ---: | ---: |')
  for (const [key, val] of focus) {
    const prev = baseline?.entries?.[key]
    lines.push(`| \`${key}\` | ${fmtKb(val.raw)} | ${fmtKb(val.gzip)} | ${baseline ? fmtDelta(val.raw, prev?.raw) : '-'} |`)
  }
  lines.push('')
}

if (current.violations.length > 0) {
  lines.push('**Chunk budget violations:**')
  for (const v of current.violations) lines.push(`- ${v}`)
  lines.push('')
}

const report = lines.join('\n')
console.log(report)

if (process.env.GITHUB_STEP_SUMMARY) {
  fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, report + '\n', 'utf8')
}

if (current.violations.length > 0) {
  process.exit(1)
}
