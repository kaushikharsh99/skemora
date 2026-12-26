import { afterEach, describe, expect, it } from 'vitest'
import { parseConfig, type ArchSpec } from '../../../engine/spec'
import { buildSemanticTree } from '../../../engine/semantic/tree'
import {
  buildFlowTimeline,
  buildVisionPatches,
  tokenizePrompt,
  DEFAULT_FLOW_PROMPT,
  type FlowStage,
} from '../../../engine/semantic/flowSimulation'
import type { DetailPreset } from '../../../engine/semantic/types'
import { buildModelAtlas, registerFlowAnimator, resolveFlowAnimator, type AtlasLayout } from '../scene3dModels'
import {
  computeHeadWindowStart,
  doesBlockMatchIsolation,
  doesConduitMatchIsolation,
  filterPairsForIsolation,
  formatHeadTooltipMeta,
  formatSoftmaxCellDetail,
  resolveActiveHeadScope,
  resolveConcreteKvBlockId,
  resolveHeadIsolation,
} from './headIsolation'
import { MASK } from './core'
import { listPlugins, registerMixer, registerProjector, registerVision } from './plugins'
import { buildTokenMixer3D as buildTokenMixer } from '../../../modular/blocks/ssm/atlas3d'
import qwen4 from '../../../../../tests/fixtures/qwen4_35b_a3b.json'
import qwen35 from '../../../../../tests/fixtures/qwen35_08b.json'
import olmo3 from '../../../../../tests/fixtures/olmo3_7b.json'
import smollm3 from '../../../../../tests/fixtures/smollm3_3b.json'
import qwen3 from './__fixtures__/Qwen_Qwen3-0.6B.json'
import gemma3 from './__fixtures__/unsloth_gemma-3-4b-it.json'
import qwen25vl from './__fixtures__/Qwen_Qwen2.5-VL-7B-Instruct.json'
import vit from './__fixtures__/google_vit-base-patch16-224.json'
import mixtral from './__fixtures__/mistralai_Mixtral-8x7B-v0.1.json'
import deepseek from './__fixtures__/deepseek-ai_DeepSeek-V2-Lite.json'
import falcon from './__fixtures__/tiiuae_falcon-7b.json'
import pythia from './__fixtures__/EleutherAI_pythia-160m.json'
import gemma2 from './__fixtures__/unsloth_gemma-2-2b.json'
import llava from './__fixtures__/llava-hf_llava-1.5-7b-hf.json'

const FIXTURES: Record<string, Record<string, unknown>> = {
  'Qwen/Qwen4-35B-A3B': qwen4,
  'Qwen/Qwen3.5-0.8B': qwen35,
  'allenai/Olmo-3-7B-Instruct': olmo3,
  'HuggingFaceTB/SmolLM3-3B': smollm3,
  'Qwen/Qwen3-0.6B': qwen3,
  'google/gemma-3-4b-it': gemma3,
  'Qwen/Qwen2.5-VL-7B-Instruct': qwen25vl,
  'google/vit-base-patch16-224': vit,
  'mistralai/Mixtral-8x7B-v0.1': mixtral,
  'deepseek-ai/DeepSeek-V2-Lite': deepseek,
  'tiiuae/falcon-7b': falcon,
  'EleutherAI/pythia-160m': pythia,
  'google/gemma-2-2b': gemma2,
  'llava-hf/llava-1.5-7b-hf': llava,
}

function build(spec: ArchSpec, preset: DetailPreset, layer = 0): { timeline: FlowStage[]; atlas: AtlasLayout } {
  const timeline = buildFlowTimeline(spec, buildSemanticTree(spec, [], layer, layer), null, {
    prompt: DEFAULT_FLOW_PROMPT,
    preset,
    selectedLayer: layer,
    selectedVisionLayer: layer,
  })
  const atlas = buildModelAtlas(spec, {
    tokens: tokenizePrompt(DEFAULT_FLOW_PROMPT, spec).map(t => ({ text: t.text, tokenId: t.tokenId })),
    grid: spec.vision ? buildVisionPatches(spec, undefined) : null,
    preset,
    selectedLayer: layer,
    selectedVisionLayer: layer,
    routing: timeline.find(s => s.moeRouting)?.moeRouting,
  })
  return { timeline, atlas }
}

const spec = (name: string) => parseConfig(FIXTURES[name], name)

describe('3D atlas <-> tour timeline contract', () => {
  for (const name of Object.keys(FIXTURES)) {
    for (const preset of [2, 3] as DetailPreset[]) {
      for (const layer of [0, 2]) {
        it(`${name} preset ${preset} layer ${layer}: every tour step animates real tensors`, () => {
          const { timeline, atlas } = build(spec(name), preset, layer)
          expect(timeline.length).toBeGreaterThan(5)
          for (const stage of timeline) {
            const flow = atlas.flows.get(stage.id)
            expect(flow, `step "${stage.id}" has no 3D flow`).toBeDefined()
            for (const p of flow!.pairs) {
              for (const id of [p.dst, p.a, p.b]) if (id) expect(atlas.blockById.has(id), `${stage.id} -> ${id}`).toBe(true)
            }
            for (const id of flow!.focus) expect(atlas.blockById.has(id), `${stage.id} focus ${id}`).toBe(true)
          }
          const ids = timeline.map(s => s.id)
          expect(new Set(ids).size).toBe(ids.length)
        })
      }
    }
  }
})

describe('layer-by-layer steps', () => {
  it('walks every layer that is not opened, in order, as a cascade', () => {
    const s = spec('Qwen/Qwen3-0.6B')
    const { timeline, atlas } = build(s, 3, 5)
    const ids = timeline.map(st => st.id)
    // Layers 0-4 come before the opened layer 5, layers 6-27 after it.
    expect(ids.indexOf('layer_stack_before')).toBeLessThan(ids.indexOf('norm_1'))
    expect(ids.indexOf('layer_stack_after')).toBe(ids.indexOf('residual_2') + 1)
    expect(timeline.find(st => st.id === 'layer_stack_before')!.layerRange).toEqual([0, 4])
    expect(timeline.find(st => st.id === 'layer_stack_after')!.layerRange).toEqual([6, s.num_layers - 1])
    const after = atlas.flows.get('layer_stack_after')!
    expect(after.kind).toBe('cascade')
    expect(after.pairs.map(p => atlas.blockById.get(p.dst)!.layer)).toEqual(Array.from({ length: s.num_layers - 6 }, (_, i) => i + 6))
    // Each pair reads the previous layer's residual: an unbroken chain.
    for (let i = 1; i < after.pairs.length; i++) expect(after.pairs[i].a).toBe(after.pairs[i - 1].dst)
  })

  it('adds a vision layer stack for VLM encoders', () => {
    const { timeline, atlas } = build(spec('Qwen/Qwen2.5-VL-7B-Instruct'), 3)
    const ids = timeline.map(st => st.id)
    expect(ids).toContain('vision_layer_stack_after')
    expect(ids.indexOf('vision_layer_stack_after')).toBe(ids.indexOf('vision_residual_2') + 1)
    expect(atlas.flows.get('vision_layer_stack_after')!.kind).toBe('cascade')
  })
})

describe('3D tensor spacing', () => {
  it('separates heads and gated projections while preserving shape, cell indices and flow dependencies', () => {
    const s = spec('Qwen/Qwen3-0.6B')
    const options = { tokens: [], grid: null, preset: 3 as const, selectedLayer: 0, selectedVisionLayer: 0 }
    const compact = buildModelAtlas(s, { ...options, depth: 'compact' })
    const standard = buildModelAtlas(s, options)
    const spread = buildModelAtlas(s, { ...options, depth: 'expanded' })
    for (const id of ['tL0_h1_scores', 'tL0_w_up2']) {
      const z = (layout: AtlasLayout) => layout.blockById.get(id)!.z
      expect(z(spread)).toBeLessThan(z(standard))
      expect(z(standard)).toBeLessThan(z(compact))
    }
    const shapes = (layout: AtlasLayout) => layout.blocks.map(b => [b.id, b.shape, b.cx, b.cy, b.cz])
    expect(shapes(spread)).toEqual(shapes(compact))
    expect(spread.flows).toEqual(compact.flows)
    for (const b of spread.blocks) {
      expect(b.z - b.dz / 2).toBeGreaterThanOrEqual(spread.bounds.min.z)
      expect(b.z + b.dz / 2).toBeLessThanOrEqual(spread.bounds.max.z)
    }
  })
})

describe('architecture accuracy', () => {
  it('places the Qwen 4 n-gram table at checkpoint layer 1 before the stream mixer', () => {
    const s = spec('Qwen/Qwen4-35B-A3B')
    expect(s.delta?.tables).toEqual([{ layer: 1, order: 3, headsPerOrder: 8, rows: 160003584, width: 128, shards: 128, kernel: 4 }])
    const { atlas, timeline } = build(s, 3, 1)
    expect(atlas.blockById.get('tL1_ngram_table')).toMatchObject({ cx: 128, cy: 1250028, cz: 128 })
    expect(atlas.blockById.get('tL1_ngram_rows')?.cy).toBe(2048)
    expect(atlas.blockById.get('tL1_ple_update')?.cz).toBe(4)
    const ids = timeline.map(stage => stage.id)
    expect(ids.slice(ids.indexOf('ngram_table'), ids.indexOf('norm_1') + 1)).toEqual(['ngram_table', 'ple_update', 'norm_1'])
    expect(atlas.flows.get('norm_1')?.pairs[0].a).toBe('tL1_ple_update')
    for (const layer of [0, 2]) expect(build(s, 3, layer).timeline.some(x => x.id === 'ngram_table')).toBe(false)
    expect(spec('Qwen/Qwen3.5-0.8B').delta?.tables).toEqual([])
    const tree = buildSemanticTree(s, [], 1, 0)
    const walkIds = (node: ReturnType<typeof buildSemanticTree>): ReturnType<typeof buildSemanticTree>[] => [
      node,
      ...(node.children ? node.children.flatMap(walkIds) : []),
    ]
    const ngramNode = walkIds(tree).find(n => n.id === 'layer_1_ngram_table')
    expect(ngramNode?.estimated_params).toBe(20480458752)
  })


  for (const [model, heads, kv] of [['Qwen/Qwen4-35B-A3B', 32, 20480], ['Qwen/Qwen3.5-0.8B', 16, 12288]] as const) {
    it(`${model} switches between recurrent state and M-RoPE attention`, () => {
      const s = spec(model)
      expect(s.vision).toMatchObject({ norm_type: 'layernorm', has_cls_token: false, post_norm: false })
      expect(s.projector?.kind).toBe('qwen_spatial_merger')
      expect(s.fusion?.mrope_section).toEqual([11, 11, 10])
      expect(s.rope_theta).toBe(10000000)
      expect(s.kv_cache_per_token_bytes).toBe(kv)
      const linear = build(s, 3, 2)
      expect(linear.atlas.blockById.get('tL2_delta_state')).toMatchObject({ cx: 128, cy: 128, cz: heads })
      expect(linear.atlas.blockById.has('tL2_h0_scores')).toBe(false)
      expect(linear.timeline.some(x => x.id === 'rope' || x.id === 'attn_scores_softmax')).toBe(false)
      expect(linear.timeline.find(x => x.id === 'attention')?.attentionMatrix).toBeUndefined()
      const full = build(s, 3, 3)
      expect(full.atlas.blockById.has('tL3_h0_scores')).toBe(true)
      expect(full.timeline.find(x => x.id === 'rope')?.title).toContain('M-RoPE')
      expect(full.timeline.some(x => x.id.startsWith('delta_'))).toBe(false)
    })
  }

  it('OLMo 3 normalizes branch outputs and switches to global attention on layer 3', () => {
    const s = parseConfig(olmo3, 'olmo3')
    expect(s.norm_mode).toBe('post')
    expect(s.attention).toMatchObject({ qk_norm: true, qk_norm_per_head: false })
    const { atlas } = build(s, 3, 2)
    expect(atlas.blockById.get('tL2_h0_scores')?.mask).toBe(MASK.sliding)
    expect(build(s, 3, 3).atlas.blockById.get('tL3_h0_scores')?.mask).toBe(MASK.causal)
    expect(atlas.flows.get('norm_1')?.pairs[0]).toMatchObject({ a: 'tL2_attn_out', dst: 'tL2_post_attn_ln' })
    expect(atlas.flows.get('norm_2')?.pairs[0]).toMatchObject({ a: 'tL2_mlp_out', dst: 'tL2_post_ffn_ln' })
  })

  it('SmolLM3 skips rotary operations across the tree, atlas and walkthrough', () => {
    const s = parseConfig(smollm3, 'smollm3')
    expect(s.rope_layers?.filter(x => !x)).toHaveLength(9)
    for (const layer of [2, 3, 4, 35]) {
      const expected = (layer + 1) % 4 !== 0
      const { atlas, timeline } = build(s, 3, layer)
      expect(JSON.stringify(buildSemanticTree(s, [], layer)).includes(`layer_${layer}_rope`)).toBe(expected)
      expect(atlas.flows.has('rope')).toBe(expected)
      expect(timeline.some(stage => stage.id === 'rope')).toBe(expected)
    }
    expect(parseConfig({ ...smollm3, no_rope_layers: null }, 'interval').rope_layers).toEqual(s.rope_layers)
    expect(parseConfig({ ...smollm3, no_rope_layer_interval: 1 }, 'explicit').rope_layers).toEqual(s.rope_layers)
  })

  it('Gemma 2 alternates local (sliding) and global attention layers', () => {
    const s = spec('google/gemma-2-2b')
    expect(s.layer_types?.slice(0, 4)).toEqual(['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'])
    const mask = (layer: number) => build(s, 3, layer).atlas.blockById.get(`tL${layer}_h0_scores`)!.mask
    expect(mask(0)).toBe(MASK.sliding)
    expect(mask(1)).toBe(MASK.causal)
  })

  it('Gemma 3 uses 5 local : 1 global layers and a prefix mask over image tokens', () => {
    const s = spec('google/gemma-3-4b-it')
    expect(s.layer_types?.slice(0, 6)).toEqual([...Array(5).fill('sliding_attention'), 'full_attention'])
    expect(build(s, 3, 0).atlas.blockById.get('tL0_h0_scores')!.mask).toBe(MASK.prefix)
  })

  it('parallel blocks (Falcon, Pythia) have one residual add and no second norm', () => {
    for (const name of ['tiiuae/falcon-7b', 'EleutherAI/pythia-160m']) {
      const s = spec(name)
      expect(s.norm_mode).toBe('parallel')
      const { atlas, timeline } = build(s, 3)
      expect(atlas.blockById.has('tL0_res1')).toBe(false)
      expect(atlas.blockById.has('tL0_ln2')).toBe(false)
      const add = atlas.flows.get('residual_2')!
      expect(add.pairs.map(p => p.b).sort()).toEqual(['tL0_attn_out', 'tL0_mlp_out'])
      expect(timeline.map(st => st.id)).not.toContain('residual_1')
    }
    expect(spec('EleutherAI/pythia-160m').parallel_norms).toBe(2)
    expect(spec('tiiuae/falcon-7b').parallel_norms).toBe(1)
  })

  it('Mixtral layers route through experts; DeepSeek-V2 uses MLA head widths', () => {
    expect(build(spec('mistralai/Mixtral-8x7B-v0.1'), 3).atlas.blockById.has('tL0_router')).toBe(true)
    const ds = spec('deepseek-ai/DeepSeek-V2-Lite')
    const mla = ds.attention!.mla!
    const q = build(ds, 3).atlas.blockById.get('tL0_h0_q')!
    expect(q.cy).toBe(mla.qk_nope_head_dim + mla.qk_rope_head_dim)
  })
})

describe('plugin registry', () => {
  afterEach(() => {
    // Restore the built-in mixer for later tests.
    registerMixer({ id: 'test-override', matches: () => false, label: () => '', build: buildTokenMixer })
  })

  it('ships the built-in plugins', () => {
    const p = listPlugins()
    expect(p.mixer).toEqual(expect.arrayContaining(['softmax-attention', 'token-mixer']))
    expect(p.ffn).toEqual(expect.arrayContaining(['mixture-of-experts', 'dense-mlp']))
    expect(p.topology).toEqual(expect.arrayContaining(['parallel', 'sequential']))
    expect(p.arch).toEqual(expect.arrayContaining(['sliding-window', 'mla', 'parallel-block', 'vlm-prefix-mask', 'windowed-vision-attention']))
    expect(p.vision).toEqual(expect.arrayContaining(['default-vision']))
    expect(p.projector).toEqual(expect.arrayContaining(['gemma3-avg-pool-projector', 'default-projector']))
    expect(p.animator).toEqual(expect.arrayContaining(['builtin-cascade', 'builtin-matmul', 'builtin-attn', 'builtin-context', 'builtin-lookup', 'builtin-add', 'builtin-map', 'builtin-focus']))
  })

  it('a newly registered plugin overrides the built-in one for matching layers', () => {
    registerMixer({ id: 'test-override', matches: cfg => cfg.stream === 'text', label: () => 'custom mixer', build: buildTokenMixer })
    const { atlas } = build(spec('Qwen/Qwen3-0.6B'), 3)
    expect(atlas.blockById.has('tL0_mixer')).toBe(true)
    expect(atlas.blockById.has('tL0_h0_q')).toBe(false)
  })

  it('supports Gemma 3 4B sandwich norms, AvgPool2d projector, hybrid prefix+sliding layers, and custom animators', () => {
    const g3 = spec('google/gemma-3-4b-it')
    const { timeline, atlas } = build(g3, 3, 0)
    // AvgPool2d projector renders mm_soft_emb_norm in addition to p_merged and p_out
    expect(atlas.blockById.has('p_norm')).toBe(true)
    expect(atlas.blockById.get('p_merged')!.name).toContain('AvgPool2d')
    // 4-norm sandwich creates explicit post-attn and post-ffn norm tensors
    expect(atlas.blockById.has('tL0_post_attn_ln')).toBe(true)
    expect(atlas.blockById.has('tL0_post_ffn_ln')).toBe(true)
    // Hybrid sliding vs full attention preserved alongside prefix mask on condensed layers
    expect(atlas.blockById.get('tC1_res')!.meta).toContain('Sliding W=1,024')
    expect(atlas.blockById.get('tC5_res')!.meta).toContain('Full Attn')
    // 33-layer cascade gets extended dwell so layers do not rush or skip
    const stackAfter = timeline.find(s => s.id === 'layer_stack_after')!
    expect(stackAfter.dwell).toBeGreaterThanOrEqual(4.5)

    // Custom projector / vision / flow animator plugins resolve and can be registered cleanly
    registerProjector({ id: 'test-proj-override', matches: () => false, build: () => { throw new Error('unused') } })
    registerVision({
      id: 'test-vis-override',
      matches: () => false,
      buildInput: () => { throw new Error('unused') },
      buildOutput: () => { throw new Error('unused') },
    })
    registerFlowAnimator({
      id: 'custom-test-anim',
      kind: 'custom_op',
      animate: () => ({ readout: 'custom step active' }),
    })
    const customAnim = resolveFlowAnimator({ kind: 'custom_op', pairs: [], focus: [] })
    expect(customAnim.id).toBe('custom-test-anim')
    expect(listPlugins().vision).toContain('test-vis-override')
    expect(listPlugins().projector).toContain('test-proj-override')
  })

  it('computes accurate Router matmul contraction dimension without concat(0 heads) and renders Shared Expert size in 3D MoE', () => {
    const q4 = spec('Qwen/Qwen4-35B-A3B')
    const { atlas } = build(q4, 3, 1)
    const sh = atlas.blockById.get('tL1_shared_expert')!
    expect(sh).toBeDefined()
    expect(sh.dimX).toContain('I_sh =')
    expect(atlas.texts.some(t => t.id === 'tL1_shared_lbl')).toBe(true)

    const routerFlow = atlas.flows.get('moe_router')!
    const pair = routerFlow.pairs[0]!
    const dstBlk = atlas.blockById.get(pair.dst)!
    const aBlk = atlas.blockById.get(pair.a!)!
    const bBlk = atlas.blockById.get(pair.b!)!
    const noop = () => {}
    const res = resolveFlowAnimator(routerFlow).animate({
      flow: routerFlow,
      progress: 0.5,
      subProgress: 0.5,
      activeIndex: 0,
      completedPairs: [],
      activePairs: [pair],
      columnTokenIds: [1, 2, 3, 4, 5],
      tmpA: [0, 0, 0] as any,
      tmpB: [0, 0, 0] as any,
      tmpC: [0, 0, 0] as any,
      block: id => {
        const blk = id === dstBlk.id ? dstBlk : id === aBlk.id ? aBlk : id === bBlk.id ? bBlk : undefined
        if (!blk) return undefined
        return {
          blk,
          setFill: noop,
          setBand: noop,
          setFocusCell: noop,
          frontPoint: (_u: number, _v: number, out: any) => out,
        }
      },
      tokenLabel: (_blk, tokIdx) => `"t${tokIdx}"`,
      addThread: noop,
    })
    expect(res?.readout).toBeDefined()
    expect(res?.readout).not.toContain('concat(0 heads)')
    expect(res?.readout).toContain(`sum over ${q4.hidden_size.toLocaleString('en-US')}`)
  })

  it('Batch B: builds bidirectional 3D Atlas without causal mask or next-token LM head on encoder_only models', () => {
    const bertSpec = parseConfig({
      model_type: 'bert',
      architectures: ['BertModel'],
      hidden_size: 384,
      num_hidden_layers: 6,
      num_attention_heads: 12,
      intermediate_size: 1536,
      max_position_embeddings: 512,
      vocab_size: 30522,
    }, 'sentence-transformers/all-MiniLM-L6-v2')
    const { atlas } = build(bertSpec, 3, 0)
    expect(atlas.blockById.get('tL0_h0_scores')?.mask).toBe(0) // MASK.none = bidirectional
    expect(atlas.blockById.get('tL0_h0_scores')?.desc).toContain('Bidirectional')
    expect(atlas.blockById.has('predictions')).toBe(false)
    expect(atlas.sections.find(s => s.id === 'text_output')?.subtitle).toContain('contextual embeddings')
  })
})

describe('Per-head Q/K/V isolation & GQA group filter (Issue #13)', () => {
  it('emits headScopes, per-head metadata, and GQA Z-conduits on 3D Deep attention views', () => {
    const qwenSpec = spec('Qwen/Qwen3-0.6B') // 16Q : 8KV (2:1 GQA)
    const { atlas } = build(qwenSpec, 3, 0)
    const scope = atlas.headScopes?.['tL0_']
    expect(scope).toEqual({
      prefix: 'tL0_',
      stream: 'text',
      layer: 0,
      totalHeads: 16,
      kvHeads: 8,
      groupSize: 2,
      windowStart: 0,
      headsShown: 4,
      isMla: false,
    })

    // Head 0 owns Group 0 KV; Head 1 shares Group 0 KV via ghost K/V + Z-conduits.
    expect(atlas.blockById.get('tL0_h0_k')?.ghost).toBeFalsy()
    expect(atlas.blockById.get('tL0_h1_k')?.ghost).toBe(true)
    expect(atlas.blockById.get('tL0_h1_scores')).toMatchObject({
      headIndex: 1,
      kvGroup: 0,
      kvOwnerHead: 0,
      headPrefix: 'tL0_',
    })
    const conduits = atlas.conduits ?? []
    expect(conduits.some(c => c.fromBlockId === 'tL0_h0_k' && c.toBlockId === 'tL0_h1_k' && c.kvGroup === 0)).toBe(true)
    expect(conduits.some(c => c.fromBlockId === 'tL0_h2_v' && c.toBlockId === 'tL0_h3_v' && c.kvGroup === 1)).toBe(true)

    // MHA model (ViT 12Q:12KV) emits zero shared GQA conduits.
    const { atlas: vitAtlas } = build(spec('google/vit-base-patch16-224'), 3, 0)
    expect(vitAtlas.headScopes?.['vL0_']).toMatchObject({ totalHeads: 12, kvHeads: 12, groupSize: 1 })
    expect(vitAtlas.conduits ?? []).toHaveLength(0)
  })

  it('spotlights Q_h, shared (K_g, V_g), and weight slice while dimming sibling heads', () => {
    const { atlas } = build(spec('Qwen/Qwen3-0.6B'), 3, 0)
    const scope = resolveActiveHeadScope(atlas, 'attn_scores_softmax', null, 3)!
    expect(scope?.prefix).toBe('tL0_')

    // Isolate Head 1 (shares KV group 0 owned by Head 0)
    const iso1 = resolveHeadIsolation(atlas, scope, 1, null)
    expect(iso1).toMatchObject({ active: true, selectedHead: 1, activeGroup: 0, ownerHead: 0 })

    // Head 1's Q, K, V, Scores, Softmax, Vout + Owner Head 0's W_K/W_V/K/V match
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h1_q')!, iso1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h1_scores')!, iso1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h1_softmax')!, iso1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h0_k')!, iso1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h0_wk')!, iso1)).toBe(true)

    // Sibling Head 0's Q/Scores and Group 1's Heads 2..3 dim cleanly
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h0_q')!, iso1)).toBe(false)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h0_scores')!, iso1)).toBe(false)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h2_k')!, iso1)).toBe(false)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h3_scores')!, iso1)).toBe(false)

    // Group 0 conduits spotlight while Group 1 conduits dim
    const conduits = atlas.conduits ?? []
    const cG0 = conduits.find(c => c.kvGroup === 0)!
    const cG1 = conduits.find(c => c.kvGroup === 1)!
    expect(doesConduitMatchIsolation(cG0, iso1)).toBe(true)
    expect(doesConduitMatchIsolation(cG1, iso1)).toBe(false)

    // KV Group 1 filter spotlights BOTH Head 2 and Head 3 while dimming Group 0
    const isoG1 = resolveHeadIsolation(atlas, scope, null, 1)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h2_q')!, isoG1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h3_scores')!, isoG1)).toBe(true)
    expect(doesBlockMatchIsolation(atlas.blockById.get('tL0_h0_q')!, isoG1)).toBe(false)
  })

  it('windows heads >= 4 cleanly and keeps flow pairs, concrete KV lookups, and softmax tooltips synced', () => {
    const qwenSpec = spec('Qwen/Qwen3-0.6B')
    const base = build(qwenSpec, 3, 0).atlas
    const baseScope = base.headScopes!['tL0_']
    const winStart = computeHeadWindowStart(7, null, baseScope)
    expect(winStart).toBe(6) // Heads 6..9 aligned to 2-head GQA groups

    const shiftedAtlas = buildModelAtlas(qwenSpec, {
      tokens: tokenizePrompt(DEFAULT_FLOW_PROMPT, qwenSpec).map(t => ({ text: t.text, tokenId: t.tokenId })),
      grid: null,
      preset: 3,
      selectedLayer: 0,
      selectedVisionLayer: 0,
      headWindowStart: winStart,
      headWindowPrefix: 'tL0_',
    })
    const shiftedScope = shiftedAtlas.headScopes!['tL0_']
    expect(shiftedScope.windowStart).toBe(6)
    expect(shiftedAtlas.blockById.get('tL0_h1_scores')).toMatchObject({ headIndex: 7, kvGroup: 3, kvOwnerHead: 6 })
    expect(shiftedAtlas.texts.some(t => t.text === 'Head 7')).toBe(true)

    const iso7 = resolveHeadIsolation(shiftedAtlas, shiftedScope, 7, null)
    const attnPairs = filterPairsForIsolation(
      shiftedAtlas.flows.get('attn_scores_softmax')!.pairs,
      iso7,
      shiftedAtlas.blockById,
    )
    expect(attnPairs.map(p => p.dst)).toEqual(['tL0_h1_scores', 'tL0_h1_softmax'])
    // Shared ghost K_7 resolves to concrete owner K_6 (`tL0_h0_k`) for glowing dependency bands!
    expect(attnPairs[0].b).toBe('tL0_h0_k')
    expect(resolveConcreteKvBlockId(shiftedAtlas.blockById.get('tL0_h1_k'), shiftedAtlas.blockById)).toBe('tL0_h0_k')

    const smBlk = shiftedAtlas.blockById.get('tL0_h1_softmax')!
    expect(formatHeadTooltipMeta(smBlk, shiftedScope, false)).toContain('Head 7 of 16 · GQA Group 3')
    expect(formatSoftmaxCellDetail(smBlk, 0, 2, shiftedAtlas.columnLabels)).toContain('Head 7')
    expect(formatSoftmaxCellDetail(smBlk, 0, 2, shiftedAtlas.columnLabels)).toContain('masked = 0')
    expect(formatSoftmaxCellDetail(smBlk, 2, 1, shiftedAtlas.columnLabels)).toContain('active softmax weight')
  })

  it('invalidates cross-tower pins on VLM stage switches, avoids restoring empty filtered pairs, and binds MLA across all headsShown', () => {
    const { atlas: vlmAtlas } = build(spec('Qwen/Qwen2.5-VL-7B-Instruct'), 3, 0)
    // Pinning vL0_ is valid on vision attention, but automatically discarded when advancing to text attention.
    expect(resolveActiveHeadScope(vlmAtlas, 'vision_attn_scores_softmax', null, 3, 'vL0_')?.prefix).toBe('vL0_')
    expect(resolveActiveHeadScope(vlmAtlas, 'attn_scores_softmax', null, 3, 'vL0_')?.prefix).toBe('tL0_')

    const { atlas: mlaAtlas } = build(spec('deepseek-ai/DeepSeek-V2-Lite'), 3, 0)
    const latentFlow = mlaAtlas.flows.get('mla_latent_proj')!
    const upFlow = mlaAtlas.flows.get('mla_up_proj')!
    expect(latentFlow.pairs.map(p => p.dst)).toContain('tL0_h1_q')
    expect(upFlow.pairs.map(p => p.dst)).toContain('tL0_h1_k')

    const mlaScope = mlaAtlas.headScopes!['tL0_']
    const iso1 = resolveHeadIsolation(mlaAtlas, mlaScope, 1, null)
    expect(filterPairsForIsolation(latentFlow.pairs, iso1, mlaAtlas.blockById).map(p => p.dst)).toEqual(['tL0_h1_q'])
    expect(
      filterPairsForIsolation([{ dst: 'tL0_h0_q', a: 'tL0_ln1', b: 'tL0_h0_wq' }], iso1, mlaAtlas.blockById),
    ).toEqual([])
  })
})
