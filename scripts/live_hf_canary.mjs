#!/usr/bin/env node
/**
 * Non-blocking live Hugging Face canary probe.
 *
 * Verifies upstream config.json / model_index.json / SafeTensors header availability
 * and uint64 header framing across representative checkpoints without downloading weights.
 */
import fs from 'node:fs'

const CANARY_REPOS = [
  { id: 'Qwen/Qwen3-0.6B', kind: 'config', stFile: 'model.safetensors' },
  { id: 'deepseek-ai/DeepSeek-V3', kind: 'config', stIndex: 'model.safetensors.index.json' },
  { id: 'google/vit-base-patch16-224', kind: 'config', stFile: 'model.safetensors' },
  { id: 'stabilityai/stable-diffusion-xl-base-1.0', kind: 'diffusers' },
  { id: 'openai/whisper-large-v3-turbo', kind: 'config', stFile: 'model.safetensors' },
]

const HEADERS = {
  Accept: 'application/json',
  'User-Agent': 'skemora-hf-canary/1.0',
}

async function fetchWithTimeout(url, opts = {}, timeoutMs = 15000) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    return await fetch(url, { ...opts, signal: ctrl.signal, headers: { ...HEADERS, ...(opts.headers || {}) } })
  } finally {
    clearTimeout(timer)
  }
}

async function probeSafeTensorsHeader(repoId, filename) {
  const url = `https://huggingface.co/${repoId}/resolve/main/${filename}`
  const resp = await fetchWithTimeout(url, { headers: { Range: 'bytes=0-65535' } })
  if (resp.status !== 200 && resp.status !== 206) {
    return { ok: false, detail: `HTTP ${resp.status} for ${filename}` }
  }
  const buf = new Uint8Array(await resp.arrayBuffer())
  if (buf.byteLength < 10) {
    return { ok: false, detail: `Short response (${buf.byteLength}B) for ${filename}` }
  }
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength)
  const headerLen = Number(dv.getBigUint64(0, true))
  if (!Number.isFinite(headerLen) || headerLen <= 2 || headerLen > 100 * 1024 * 1024) {
    return { ok: false, detail: `Invalid SafeTensors header length ${headerLen}` }
  }
  const firstByte = buf[8]
  if (firstByte !== 0x7b) {
    return { ok: false, detail: `Expected '{' (0x7b) at byte 8, got 0x${firstByte.toString(16)}` }
  }
  return { ok: true, detail: `${filename} headerLen=${headerLen}B` }
}

async function probeRepo(entry) {
  const base = `https://huggingface.co/${entry.id}/resolve/main`
  const metaFile = entry.kind === 'diffusers' ? 'model_index.json' : 'config.json'
  const metaResp = await fetchWithTimeout(`${base}/${metaFile}`)
  if (!metaResp.ok) {
    return { repo: entry.id, ok: false, meta: `HTTP ${metaResp.status} (${metaFile})`, tensors: '-' }
  }
  const metaJson = await metaResp.json()
  const metaInfo = entry.kind === 'diffusers'
    ? `class=${metaJson._class_name ?? 'unknown'}`
    : `type=${metaJson.model_type ?? 'unknown'} layers=${metaJson.num_hidden_layers ?? metaJson.num_layers ?? '?'}`

  let st = { ok: true, detail: 'skipped' }
  if (entry.stFile) {
    st = await probeSafeTensorsHeader(entry.id, entry.stFile)
  } else if (entry.stIndex) {
    const idxResp = await fetchWithTimeout(`${base}/${entry.stIndex}`)
    if (!idxResp.ok) {
      st = { ok: false, detail: `HTTP ${idxResp.status} (${entry.stIndex})` }
    } else {
      const idxJson = await idxResp.json()
      const shardCount = new Set(Object.values(idxJson.weight_map ?? {})).size
      const firstShard = Object.values(idxJson.weight_map ?? {})[0]
      if (typeof firstShard === 'string') {
        const probe = await probeSafeTensorsHeader(entry.id, firstShard)
        st = { ok: probe.ok, detail: `${shardCount} shards; ${probe.detail}` }
      } else {
        st = { ok: false, detail: 'Empty weight_map' }
      }
    }
  }

  return { repo: entry.id, ok: st.ok, meta: metaInfo, tensors: st.detail }
}

const results = []
for (const entry of CANARY_REPOS) {
  try {
    results.push(await probeRepo(entry))
  } catch (err) {
    results.push({ repo: entry.id, ok: false, meta: String(err?.message ?? err), tensors: 'error' })
  }
}

const failed = results.filter(r => !r.ok)
const lines = [
  '## Live Hugging Face Canary Report',
  '',
  '| Repo | Status | Config | SafeTensors |',
  '| --- | --- | --- | --- |',
  ...results.map(r => `| \`${r.repo}\` | ${r.ok ? 'PASS' : 'WARN'} | ${r.meta} | ${r.tensors} |`),
  '',
  failed.length === 0
    ? 'All canary repos responded with valid config and SafeTensors headers.'
    : `${failed.length} canary repo(s) returned warnings.`,
]
const report = lines.join('\n')
console.log(report)
if (process.env.GITHUB_STEP_SUMMARY) {
  fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, report + '\n', 'utf8')
}

const strict = process.argv.includes('--strict')
if (strict && failed.length > 0) {
  process.exit(1)
}
