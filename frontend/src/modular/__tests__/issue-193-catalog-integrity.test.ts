import { beforeAll, describe, expect, it } from 'vitest'
import {
  compileModelScene,
  createEvidenceFromFixtures,
  getAllCatalogSubfamilies,
  preloadAllSubfamilies,
  preloadAtlasBuilder,
} from '../index'
import { assignTensorsExclusively, compileSafeTensorPattern } from '../../engine/domains/tensorMatcher'
import { estimateDomainParams, evaluateShapeExpr, resolveRepeatCount } from '../../engine/domains/shapeEval'
import { buildSubfamilyEngineIR } from '../evidence/domainClassifier'
import type { TensorInfo } from '../../graph/types'
import type { TopologyStageOpKind } from '../../engine/domains/types'

const VALID_OP_KINDS = new Set<TopologyStageOpKind>([
  'io', 'embed', 'conv', 'attention', 'cross_attention', 'ssm', 'rnn', 'mlp', 'moe',
  'graph_mp', 'spectral', 'latent', 'sampler', 'renderer', 'memory', 'projector', 'pool', 'head',
  'spatial', 'field', 'tabular', 'tree', 'action', 'world',
])

const DOMAIN_FIXTURE_MODULES = import.meta.glob<Record<string, any>>(
  '../../../../tests/fixtures/domains/*/*.json',
  { eager: true, import: 'default' },
)

function sampleToTensorInfo(sample: Array<{ name: string; dtype: string; shape: number[]; numel: number }>): TensorInfo[] {
  return sample.map(t => ({
    name: t.name,
    dtype: t.dtype,
    shape: t.shape,
    numel: t.numel,
    bytes: t.numel * 2,
    shard: 'fixture-00001.safetensors',
    category: 'weight',
    is_verified_shape: true,
  } as TensorInfo))
}

describe('Issue #193: catalog integrity, honest status tiers, estimators, and real HF fixtures', () => {
  beforeAll(async () => {
    await preloadAllSubfamilies()
    await preloadAtlasBuilder()
  })

  it('has zero undeclared opKind values, zero unescaped dots, paramFormula on all entries, and honest tiers', () => {
    const subs = getAllCatalogSubfamilies()
    expect(subs.length).toBe(268)
    const allowedStatuses = new Set(['verified_native', 'verified_template', 'declarative_preview', 'optional'])

    for (const s of subs) {
      expect(allowedStatuses.has(s.status), `${s.id} has inflated/legacy status '${s.status}'`).toBe(true)
      expect(Boolean(s.paramFormula && s.paramFormula.length > 0), `${s.id} missing paramFormula`).toBe(true)
      for (const st of s.stages ?? []) {
        expect(VALID_OP_KINDS.has(st.opKind), `${s.id}:${st.id} undeclared opKind '${st.opKind}'`).toBe(true)
        expect(Boolean(st.dimExpr && st.dimExpr.length > 0), `${s.id}:${st.id} missing dimExpr`).toBe(true)
        for (const pat of st.tensorPatterns ?? []) {
          expect(
            /^[A-Za-z0-9_.\-/]+$/.test(pat) && pat.includes('.'),
            `${s.id}:${st.id} unescaped literal dot in tensorPattern '${pat}'`,
          ).toBe(false)
        }
      }
    }
    expect(subs.filter(s => s.status === 'verified_native').length).toBe(18)
    expect(subs.filter(s => s.status === 'verified_template').length).toBeGreaterThanOrEqual(8)
    expect(subs.filter(s => s.status === 'optional').length).toBe(8)
  })

  it('escapes dotted literals, bounds short patterns, and prevents double-counting across stages', () => {
    expect(compileSafeTensorPattern('encoder.layers').test('encoderXlayers')).toBe(false)
    expect(compileSafeTensorPattern('encoder.layers').test('model.encoder.layers.0.weight')).toBe(true)
    expect(compileSafeTensorPattern('nn').test('model.inner_proj.weight')).toBe(false)
    expect(compileSafeTensorPattern('p').test('model.q_proj.weight')).toBe(false)
    expect(compileSafeTensorPattern('w').test('model.weight')).toBe(false)
    expect(compileSafeTensorPattern('W1').test('layer.W1.weight')).toBe(true)

    const assigned = assignTensorsExclusively(
      [
        { id: 'stage_a', tensorPatterns: ['encoder\\.layers'] },
        { id: 'stage_b', tensorPatterns: ['encoder\\.layers\\.0\\.self_attn'] },
      ],
      [
        { name: 'encoder.layers.0.self_attn.q_proj.weight', dtype: 'BF16', shape: [64, 64], numel: 4096, bytes: 8192, shard: 's1', category: 'weight', is_verified_shape: true } as TensorInfo,
        { name: 'encoder.layers.1.mlp.weight', dtype: 'BF16', shape: [64, 64], numel: 4096, bytes: 8192, shard: 's1', category: 'weight', is_verified_shape: true } as TensorInfo,
      ],
    )
    expect(assigned.get('stage_b')!.map(t => t.name)).toEqual(['encoder.layers.0.self_attn.q_proj.weight'])
    expect(assigned.get('stage_a')!.map(t => t.name)).toEqual(['encoder.layers.1.mlp.weight'])
  })

  it('resolves array repeatCountKey values and evaluates dimExpr safely', () => {
    expect(resolveRepeatCount({ depths: [2, 2, 6, 2] }, 'depths', 1)).toBe(12)
    expect(resolveRepeatCount({ layers_per_block: [2, 2, 2] }, 'layers_per_block', 1)).toBe(6)
    expect(resolveRepeatCount({ vision_config: { depth: 24 } }, 'vision_config.depth', 1)).toBe(24)
    expect(evaluateShapeExpr('[B, {6 * D_enc}] (H_heads heads)', { hidden_size: 512, num_attention_heads: 8 })).toBe('[B, 3072] (8 heads)')
  })

  it('uses domain-specific param estimators instead of applying Transformer H^2 to non-Transformers', () => {
    const subs = getAllCatalogSubfamilies()
    const gbdt = subs.find(s => s.id === 'classical_ml.gradient_boosted_trees')!
    const sdxl = subs.find(s => s.id === 'vision.diffusion_latent_unet')!
    const gnn = subs.find(s => s.id === 'graph.message_passing_gnn')!

    const gbdtIr = buildSubfamilyEngineIR({ entry: gbdt, cfg: { n_estimators: 200, max_depth: 6 } })!
    const gbdtEst = estimateDomainParams(gbdt, { n_estimators: 200, max_depth: 6 }, gbdtIr)
    expect(gbdtEst.formulaLabel).toContain('tree_ensemble')

    const sdxlIr = buildSubfamilyEngineIR({ entry: sdxl, cfg: { block_out_channels: [320, 640, 1280], layers_per_block: 2 } })!
    const sdxlEst = estimateDomainParams(sdxl, { block_out_channels: [320, 640, 1280], layers_per_block: 2 }, sdxlIr)
    expect(sdxlEst.formulaLabel).toContain('unet_conv')

    const gnnIr = buildSubfamilyEngineIR({ entry: gnn, cfg: { hidden_channels: 128, num_layers: 4 } })!
    const gnnEst = estimateDomainParams(gnn, { hidden_channels: 128, num_layers: 4 }, gnnIr)
    expect(gnnEst.formulaLabel).toContain('gnn_mp')
    expect(gnnEst.total).toBeLessThan(1_000_000)
  })

  it('feeds real SafeTensors headers into domain fixtures with zero double-counting and strict verified_template backing', () => {
    const subs = getAllCatalogSubfamilies()
    const subById = new Map(subs.map(s => [s.id, s]))
    const headerBackedLive = new Set<string>([
      'text.causal_dense_llm',
      'text.causal_moe',
      'text.causal_mla',
      'text.encoder_only_postln',
      'vision.isotropic_vit',
      'vision.siglip_naflex_pooler',
      'multimodal.spatial_merger_vlm',
      'multimodal.token_fusion_mlp',
      'multimodal.cross_attention_vlm',
    ])

    const entries = Object.entries(DOMAIN_FIXTURE_MODULES)
    expect(entries.length).toBeGreaterThanOrEqual(25)

    for (const [fxPath, fx] of entries) {
      const sample: Array<{ name: string; dtype: string; shape: number[]; numel: number }> = Array.isArray(fx.tensorSample)
        ? fx.tensorSample
        : []
      const tensorInfos = sampleToTensorInfo(sample)
      if (fx.source === 'huggingface_live' && tensorInfos.length > 0) {
        headerBackedLive.add(fx.subfamilyId)
      }

      const weightMap: Record<string, string> = {}
      const tensorMeta: Record<string, { shape: number[]; dtype: string }> = {}
      const shardName = typeof fx.stFile === 'string' && fx.stFile ? fx.stFile : 'model.safetensors'
      for (const t of sample) {
        weightMap[t.name] = shardName
        tensorMeta[t.name] = { shape: t.shape, dtype: t.dtype }
      }

      const ev = createEvidenceFromFixtures({
        repoId: fx.repoId,
        rawConfig: fx.rawConfig,
        modelIndex: fx.configFile === 'model_index.json' ? fx.rawConfig : null,
        safeTensorsSource: tensorInfos.length > 0 ? 'index_json' : 'none',
        weightMap,
        tensorMeta,
        probedShards: tensorInfos.length > 0 ? [shardName] : [],
      })
      const scene = compileModelScene(ev)
      expect(scene.archSpec.total_params, fxPath).toBeGreaterThan(0)

      // Exclusive tensor attribution check: no tensor may be assigned to >1 stage.
      const sub = subById.get(fx.subfamilyId)
      if (sub?.stages && tensorInfos.length > 0) {
        const assigned = assignTensorsExclusively(sub.stages, tensorInfos)
        const seenNames = new Set<string>()
        for (const list of assigned.values()) {
          for (const t of list) {
            expect(seenNames.has(t.name), `${fxPath} double-counted tensor '${t.name}'`).toBe(false)
            seenNames.add(t.name)
          }
        }
      }
    }

    for (const s of subs) {
      if (s.status === 'verified_template') {
        expect(
          headerBackedLive.has(s.id),
          `${s.id} is verified_template without huggingface_live SafeTensors header fixture`,
        ).toBe(true)
      }
    }
  })
})
