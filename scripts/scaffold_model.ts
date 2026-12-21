#!/usr/bin/env node
/**
 * One-Command Sparse Showcase Scaffolder (`scripts/scaffold_model.ts`).
 * Usage:
 *   npm --prefix frontend run new:model -- <hf-repo-id> [--dry-run]
 */
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { compileModelScene, loadModelEvidence } from '../frontend/src/modular'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.resolve(__dirname, '..')
const SHOWCASES_DIR = path.join(ROOT, 'frontend', 'src', 'modular', 'custom', 'showcases')

function slugify(repoId: string): string {
  const leaf = repoId.split('/').pop() ?? repoId
  return leaf.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '')
}

async function main(): Promise<void> {
  const args = process.argv.slice(2)
  const dryRun = args.includes('--dry-run')
  const repoId = args.find(a => !a.startsWith('--')) ?? ''
  if (!repoId) {
    console.error('Usage: npm --prefix frontend run new:model -- <hf-repo-id> [--dry-run]')
    process.exit(1)
  }

  console.log(`Loading dual-source evidence for '${repoId}'...`)
  const evidence = await loadModelEvidence(repoId)
  const scene = compileModelScene(evidence)
  const slug = slugify(repoId)
  const timeline = scene.buildFlowTimeline({
    prompt: 'Sample prompt',
    preset: 3,
    selectedLayer: 0,
    selectedVisionLayer: 0,
  })

  console.log(`Archetype:  ${scene.detection.archetypeId}`)
  console.log(`Subfamily:  ${scene.detection.subfamilyId}`)
  console.log(`Stage IDs:  ${timeline.map(s => s.id).join(', ')}`)

  const template = `import type { CustomShowcaseRecord } from '../types'

const SHOWCASE: CustomShowcaseRecord = {
  id: ${JSON.stringify(slug)},
  repoIds: [${JSON.stringify(repoId)}],
  mode: 'polish',
  family: ${JSON.stringify(scene.detection.domainFamily)},
  subfamilyId: ${JSON.stringify(scene.detection.subfamilyId)},
  archetypeId: ${JSON.stringify(scene.detection.archetypeId)},
  displayName: ${JSON.stringify(scene.archSpec.name)},
  paperOrFamily: ${JSON.stringify(scene.archSpec.architecture)},
  architectureSummary:
    'TODO: concise quantitative summary of distinctive non-weight mechanics.',
  distinctiveMechanisms: [
    ${JSON.stringify(`TODO: replace with verified architectural highlight from ${repoId}`)},
  ],
  liveExplanationFocus:
    'TODO: highlight signature forward-pass behaviors.',
}

export default SHOWCASE
`
  const outPath = path.join(SHOWCASES_DIR, `${slug}.ts`)
  if (dryRun) {
    console.log(`\n[dry-run] Would write ${path.relative(ROOT, outPath)}`)
    return
  }
  fs.mkdirSync(SHOWCASES_DIR, { recursive: true })
  fs.writeFileSync(outPath, template, 'utf-8')
  console.log(`Wrote ${path.relative(ROOT, outPath)}`)
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
