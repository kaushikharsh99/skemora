import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { buildRepoDiscoveryPlan } from './graph/discovery'
import {
  buildStructuralArchSpec,
  buildStructuralModuleTree,
  isStructuralQuantScaleName,
  normalizePackedQuantTensors,
} from './engine/structural/structuralGraph'
import { getQuantOwnerBasePath, isQuantAuxTensorName } from './engine/quantization/schemes'
import { compileBlockGraphFromSpec } from './modular/graph/compiler'
import { createEvidenceFromFixtures } from './modular/evidence/loader'
import { compileModelScene } from './modular/compiler'
import { buildStructuralSemanticTree, computeStructuralDiagramLayout } from './engine/structural/structuralSemantic'
import { buildModelAtlas } from './visualization/diagram/atlas/buildAtlas'
import { buildFlowTimeline } from './engine/semantic/flowSimulation'
import { narrateStage } from './visualization/diagram/scene3dNarration'
import { renderSemanticDiagram } from './engine/semantic/render'
import { registerLocalCheckpointFiles, clearLocalCheckpoints, getLocalCheckpoint } from './engine/structural/localCheckpoint'
import { fetchArchSpec, clearApiCache } from './shared/api/api'
import type { TensorInfo } from './graph/types'

function makeTensor(name: string, shape: number[], dtype = 'BF16', shard = 'model.safetensors'): TensorInfo {
  const numel = shape.reduce((a, b) => a * b, 1)
  return {
    name,
    shape,
    dtype,
    numel,
    bytes: numel * (dtype === 'U8' ? 1 : 2),
    shard,
    layer: null,
    module: 'unknown',
    category: 'unknown',
    expert: null,
    is_verified_shape: true,
  }
}

describe('Universal SafeTensors Auto-Discovery (PR 1)', () => {
  const originalFetch = globalThis.fetch

  beforeEach(() => {
    clearApiCache()
    clearLocalCheckpoints()
  })

  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  it('plans canonical weight sources for Diffusers pipelines without double-counting fp16/monolithic dumps', () => {
    const entries = [
      { path: 'model_index.json', type: 'file' },
      { path: 'sd_xl_base_1.0.safetensors', type: 'file' },
      { path: 'text_encoder/config.json', type: 'file' },
      { path: 'text_encoder/model.safetensors', type: 'file' },
      { path: 'text_encoder/model.fp16.safetensors', type: 'file' },
      { path: 'unet/config.json', type: 'file' },
      { path: 'unet/diffusion_pytorch_model.safetensors', type: 'file' },
      { path: 'unet/diffusion_pytorch_model.fp16.safetensors', type: 'file' },
      { path: 'vae/config.json', type: 'file' },
      { path: 'vae/diffusion_pytorch_model.safetensors', type: 'file' },
      { path: 'scheduler/scheduler_config.json', type: 'file' },
    ]
    const modelIndex = {
      _class_name: 'StableDiffusionXLPipeline',
      text_encoder: ['transformers', 'CLIPTextModel'],
      unet: ['diffusers', 'UNet2DConditionModel'],
      vae: ['diffusers', 'AutoencoderKL'],
      scheduler: ['diffusers', 'EulerDiscreteScheduler'],
    }
    const plan = buildRepoDiscoveryPlan(entries, modelIndex)
    expect(plan.modelIndexPath).toBe('model_index.json')
    expect(plan.weightSources.map(w => w.path)).toEqual([
      'text_encoder/model.safetensors',
      'unet/diffusion_pytorch_model.safetensors',
      'vae/diffusion_pytorch_model.safetensors',
    ])
    expect(plan.weightSources.map(w => w.componentPrefix)).toEqual(['text_encoder.', 'unet.', 'vae.'])
  })

  it('discovers both root model and subfolder codec components for multi-container HF models (OmniVoice-style)', () => {
    const entries = [
      { path: 'config.json', type: 'file' },
      { path: 'model.safetensors', type: 'file' },
      { path: 'audio_tokenizer/config.json', type: 'file' },
      { path: 'audio_tokenizer/model.safetensors', type: 'file' },
    ]
    const plan = buildRepoDiscoveryPlan(entries, null)
    expect(plan.weightSources.map(w => `${w.componentPrefix}|${w.path}`)).toEqual([
      '|model.safetensors',
      'audio_tokenizer.|audio_tokenizer/model.safetensors',
    ])
  })

  it('unpacks NVFP4 packed U8 weights with 16:2 companion scales and filters quant_scale side tensors', () => {
    const tensors = [
      makeTensor('layers.0.mlp.w.weight', [1024, 512], 'U8'),
      makeTensor('layers.0.mlp.w.weight_scale', [1024, 64], 'F8_E4M3'),
      makeTensor('layers.0.norm.weight', [1024], 'BF16'),
    ]
    const { cleaned, nvfp4Count, quantScaleCount } = normalizePackedQuantTensors(tensors)
    expect(nvfp4Count).toBe(1)
    expect(quantScaleCount).toBe(1)
    expect(cleaned.find(t => t.name === 'layers.0.mlp.w.weight')?.shape).toEqual([1024, 1024])
    expect(cleaned.find(t => t.name === 'layers.0.mlp.w.weight')?.dtype).toBe('NVFP4')
  })

  it('collapses both contiguous and interleaved repeating numbered blocks by structural signature without param drift', () => {
    const tensors: TensorInfo[] = [makeTensor('conv_in.weight', [320, 4, 3, 3])]
    for (let i = 0; i < 6; i++) {
      // Interleaved even (small) and odd (large) attention blocks
      const dim = i % 2 === 0 ? 512 : 1024
      tensors.push(makeTensor(`blocks.${i}.attn.q_proj.weight`, [dim, dim]))
      tensors.push(makeTensor(`blocks.${i}.norm.weight`, [dim]))
    }
    const { root, totalVerifiedParams } = buildStructuralModuleTree(tensors)
    const rawSum = tensors.reduce((s, t) => s + (t.numel ?? 0), 0)
    expect(totalVerifiedParams).toBe(rawSum)

    const blocksContainer = root.children.find(c => c.name === 'blocks')!
    expect(blocksContainer.children.length).toBe(2)
    expect(blocksContainer.children[0].repeatCount).toBe(3)
    expect(blocksContainer.children[0].repeatIndices).toEqual([0, 2, 4])
    expect(blocksContainer.children[1].repeatCount).toBe(3)
    expect(blocksContainer.children[1].repeatIndices).toEqual([1, 3, 5])
  })

  it('builds 2D SVG, 3D Atlas, FlowTimeline, and Narrations cleanly for structural models', () => {
    const tensors = [
      makeTensor('unet.conv_in.weight', [320, 4, 3, 3], 'F16'),
      makeTensor('unet.blocks.0.attn.q.weight', [320, 320], 'F16'),
      makeTensor('unet.blocks.1.attn.q.weight', [320, 320], 'F16'),
      makeTensor('vae.encoder.conv_in.weight', [128, 3, 3, 3], 'F16'),
    ]
    const spec = buildStructuralArchSpec('stabilityai/sdxl-test', tensors, {
      modelIndex: { _class_name: 'StableDiffusionXLPipeline' },
    })
    expect(spec.modality).toBe('structural')
    expect(spec.structural?.componentNames).toEqual(['unet', 'vae'])

    const tree = buildStructuralSemanticTree(spec)
    const layout = computeStructuralDiagramLayout(tree, spec, {
      preset: 3,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    const svg = renderSemanticDiagram(layout, spec, {
      preset: 3,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedNodeId: null,
      focusedNodeId: null,
    })
    expect(svg).toContain('StableDiffusionXLPipeline')
    expect(svg).toContain('unet')

    const atlas = buildModelAtlas(spec, {
      tokens: [],
      grid: null,
      preset: 2,
      selectedLayer: 0,
      selectedVisionLayer: 0,
    })
    expect(atlas.blocks.length).toBeGreaterThan(2)
    expect(atlas.sections.length).toBe(2)

    const timeline = buildFlowTimeline(spec, tree, layout, {
      preset: 2,
      selectedLayer: 0,
      selectedVisionLayer: 0,
      prompt: 'test',
    })
    expect(timeline.length).toBe(2)
    for (const stage of timeline) {
      expect(atlas.flows.has(stage.id)).toBe(true)
      const narr = narrateStage(stage, { spec, tokens: [], grid: null, layer: 0, visionLayer: 0 })
      expect(narr.headline).toBeTruthy()
    }
  })

  it('parses local .safetensors binary headers completely offline without fetching HF', async () => {
    const headerJson = JSON.stringify({
      'encoder.conv1.weight': { dtype: 'F16', shape: [64, 3, 3, 3], data_offsets: [0, 3456] },
      'encoder.norm1.weight': { dtype: 'F16', shape: [64], data_offsets: [3456, 3584] },
    })
    const hdrBytes = new TextEncoder().encode(headerJson)
    const buf = new Uint8Array(8 + hdrBytes.length)
    new DataView(buf.buffer).setBigUint64(0, BigInt(hdrBytes.length), true)
    buf.set(hdrBytes, 8)
    const file = new File([buf], 'my-custom-conv.safetensors', { type: 'application/octet-stream' })

    const modelId = await registerLocalCheckpointFiles([file])
    expect(modelId).toBe('local/my-custom-conv')
    const spec = await fetchArchSpec(modelId)
    expect(spec.modality).toBe('structural')
    expect(spec.structural?.sourceKind).toBe('local_safetensors')
    expect(spec.verified_params).toBe(64 * 3 * 3 * 3 + 64)
  })

  // https://github.com/kaushikharsh99/skemora/issues/109
  it('annotates local .safetensors tensors with their real layer/module/category, matching the remote loading path', async () => {
    const headerJson = JSON.stringify({
      'model.layers.0.self_attn.q_proj.weight': { dtype: 'F16', shape: [4096, 4096], data_offsets: [0, 33554432] },
    })
    const hdrBytes = new TextEncoder().encode(headerJson)
    const buf = new Uint8Array(8 + hdrBytes.length)
    new DataView(buf.buffer).setBigUint64(0, BigInt(hdrBytes.length), true)
    buf.set(hdrBytes, 8)
    const file = new File([buf], 'q-proj-layer0.safetensors', { type: 'application/octet-stream' })

    const modelId = await registerLocalCheckpointFiles([file])
    const bundle = getLocalCheckpoint(modelId)
    expect(bundle).not.toBeNull()

    const tensor = bundle!.inventory.tensors.find((t) => t.name === 'model.layers.0.self_attn.q_proj.weight')
    expect(tensor).toBeDefined()
    // Before the fix, local tensors kept the 'unknown'/null placeholders set
    // by buildLocalTensors and were never run through annotate(), unlike
    // the equivalent remote (Hugging Face) loading path.
    expect(tensor!.layer).toBe(0)
    expect(tensor!.module).toBe('q_proj')
    expect(tensor!.category).toBe('attention')
  })

  it('automatically classifies known Diffusers pipelines and falls back to Structural Auto-Discovery for unknown pipelines without root config.json', async () => {
    const makeHdrProbe = (tensors: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>) => {
      const hdrBytes = new TextEncoder().encode(JSON.stringify(tensors))
      const probe = new Uint8Array(8 + hdrBytes.length)
      new DataView(probe.buffer).setBigUint64(0, BigInt(hdrBytes.length), true)
      probe.set(hdrBytes, 8)
      return probe
    }

    const sdProbe = makeHdrProbe({
      'conv_in.weight': { dtype: 'F16', shape: [320, 4, 3, 3], data_offsets: [0, 23040] },
    })
    const unknownProbe = makeHdrProbe({
      'proj_alpha.weight': { dtype: 'F16', shape: [64, 64], data_offsets: [0, 8192] },
    })

    const makeMockFetch = (
      className: string,
      compFolder: string,
      compSpec: [string, string],
      weightFile: string,
      probe: Uint8Array
    ) =>
      vi.fn(async (url: any) => {
        const s = String(url)
        if (s.endsWith('/raw/main/config.json')) return { ok: false, status: 404 } as any
        if (s.endsWith('/raw/main/model_index.json')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ _class_name: className, [compFolder]: compSpec }),
          } as any
        }
        if (s.includes('/api/models/') && s.includes('/tree/')) {
          return {
            ok: true,
            status: 200,
            json: async () => [
              { path: 'model_index.json', type: 'file' },
              { path: `${compFolder}/${weightFile}`, type: 'file' },
            ],
          } as any
        }
        if (s.includes(`${compFolder}/${weightFile}`)) {
          return {
            ok: true,
            status: 206,
            headers: new Headers({ 'Content-Range': `bytes 0-${probe.length - 1}/99999` }),
            arrayBuffer: async () => probe.buffer,
          } as any
        }
        return { ok: false, status: 404 } as any
      }) as any

    // Unknown SafeTensors-only repo without config.json or model_index.json falls back cleanly to Structural Auto-Discovery
    globalThis.fetch = vi.fn(async (url: any) => {
      const s = String(url)
      if (s.endsWith('/resolve/main/model.safetensors')) {
        return {
          ok: true,
          status: 206,
          headers: new Headers({ 'Content-Range': `bytes 0-${unknownProbe.length - 1}/99999` }),
          arrayBuffer: async () => unknownProbe.buffer,
        } as any
      }
      return { ok: false, status: 404 } as any
    }) as any
    const unknownSpec = await fetchArchSpec('custom/unknown-test')
    expect(unknownSpec.modality).toBe('structural')
    expect(unknownSpec.verified_params).toBe(64 * 64)

    // Known Diffusers pipeline routes cleanly to its modular Vision/Diffusion subfamily
    globalThis.fetch = makeMockFetch('StableDiffusionPipeline', 'unet', ['diffusers', 'UNet2D'], 'diffusion_pytorch_model.safetensors', sdProbe)
    const sdSpec = await fetchArchSpec('diffusers/sd-test')
    expect(sdSpec.modality).toBe('vision')
    expect(sdSpec.architecture).toBe('StableDiffusionPipeline')
    expect(sdSpec.subfamilyGraph?.nodes.length).toBeGreaterThanOrEqual(3)
    expect(sdSpec.verified_params).toBe(320 * 4 * 3 * 3)
  })

  // https://github.com/kaushikharsh99/skemora/issues/163
  it('preserves memberTensorNames across 32 collapsed structural layers so coverage stays accurate (#163)', () => {
    const tensors: TensorInfo[] = [makeTensor('model.embed_tokens.weight', [1024, 256])]
    for (let i = 0; i < 32; i++) {
      tensors.push(makeTensor(`model.layers.${i}.self_attn.q_proj.weight`, [256, 256]))
      tensors.push(makeTensor(`model.layers.${i}.mlp.up_proj.weight`, [512, 256]))
      tensors.push(makeTensor(`model.layers.${i}.mlp.experts.0.w1.weight`, [128, 256]))
      tensors.push(makeTensor(`model.layers.${i}.mlp.experts.1.w1.weight`, [128, 256]))
    }
    const spec = buildStructuralArchSpec('custom/struct-32l', tensors)
    const graph = compileBlockGraphFromSpec(spec, { tensors })
    expect(graph.isStructural).toBe(true)
    expect(graph.unmappedTensors).toEqual([])
    expect(graph.tensorCoveragePct).toBe(100)
  })

  it('reports 0 verified params and unknown/unverified status when shapes are null (#163)', () => {
    const tensors: TensorInfo[] = Array.from({ length: 500 }, (_, i) => ({
      name: `layer.${i}.weight`,
      shape: null,
      dtype: 'BF16',
      numel: null,
      bytes: null,
      shard: 'model.safetensors',
      layer: null,
      module: 'unknown',
      category: 'unknown',
      expert: null,
      is_verified_shape: false,
    }))
    const { root, totalVerifiedParams } = buildStructuralModuleTree(tensors)
    expect(root.params).toBe(0)
    expect(root.verifiedParams).toBe(0)
    expect(totalVerifiedParams).toBe(0)

    const spec = buildStructuralArchSpec('custom/null-shapes', tensors)
    expect(spec.verified_params).toBe(0)
    expect(spec.total_params).toBe(0)
    expect(spec.param_source).toBe('unknown')
    expect(spec.verification?.status).toBe('unverified')

    // Degenerate zero-sized dim returns 0, while explicit 0-D scalar with numel=1 counts as 1
    const mixed = buildStructuralModuleTree([
      { ...tensors[0], name: 'empty.weight', shape: [10, 0], numel: null, is_verified_shape: true },
      { ...tensors[0], name: 'scalar.weight', shape: [], numel: 1, is_verified_shape: true },
    ])
    expect(mixed.totalVerifiedParams).toBe(1)
  })

  it('keeps legitimate *_scale parameters on non-NVFP4 checkpoints while stripping real NVFP4 sidecars (#163)', () => {
    const legitNames = [
      'logit_scale',
      'vision_model.encoder.layers.0.layer_scale',
      'model.layers.0.self_attn.attn_scale',
      'model.layers.0.gamma_scale',
      'model.layers.0.mlp.proj_scale',
    ]
    for (const n of legitNames) {
      expect(isQuantAuxTensorName(n)).toBe(false)
      expect(isStructuralQuantScaleName(n)).toBe(false)
    }

    const nonNvfp4 = legitNames.map(n => makeTensor(n, [64], 'F32'))
    const res = normalizePackedQuantTensors(nonNvfp4)
    expect(res.nvfp4Count).toBe(0)
    expect(res.quantScaleCount).toBe(0)
    expect(res.cleaned.map(t => t.name)).toEqual(legitNames)

    // Real packed U8 tensor with companion bare `_scale` and `_amax` still strips its sidecars
    const packed = [
      makeTensor('layers.0.mlp.w', [128, 64], 'U8'),
      makeTensor('layers.0.mlp.w_scale', [128, 8], 'F8_E4M3'),
      makeTensor('layers.0.mlp.w_amax', [1], 'F32'),
      makeTensor('logit_scale', [1], 'F32'),
    ]
    const packedRes = normalizePackedQuantTensors(packed)
    expect(packedRes.nvfp4Count).toBe(1)
    expect(packedRes.quantScaleCount).toBe(2)
    expect(packedRes.cleaned.map(t => t.name)).toEqual(['layers.0.mlp.w', 'logit_scale'])

    // Explicit global-scale and ModelOpt quantizer _amax side tensors still classify as aux
    const explicitQuantAux = [
      'model.layers.0.self_attn.q_proj.weight_global_scale',
      'model.layers.0.self_attn.q_proj.input_global_scale',
      'model.layers.0.self_attn.q_proj.weight_quantizer._amax',
      'model.layers.0.self_attn.q_proj.input_quantizer._amax',
    ]
    for (const n of explicitQuantAux) {
      expect(isQuantAuxTensorName(n)).toBe(true)
      expect(isStructuralQuantScaleName(n)).toBe(true)
      expect(getQuantOwnerBasePath(n)).toBe('model.layers.0.self_attn.q_proj')
    }
  })

  it('keeps kv_a_proj_with_mqa and self_attn.wo in attention and stops wildcard variant_* coverage inflation (#163)', () => {
    const weightMap: Record<string, string> = {
      'model.embed_tokens.weight': 's1.safetensors',
      'model.norm.weight': 's1.safetensors',
      'lm_head.weight': 's1.safetensors',
      'model.layers.0.self_attn.kv_a_proj_with_mqa.weight': 's1.safetensors',
      'model.layers.0.self_attn.wo.weight': 's1.safetensors',
      'model.layers.0.mlp.wi.weight': 's1.safetensors',
      'model.layers.0.mlp.wo.weight': 's1.safetensors',
      'model.layers.0.mystery_adapter_blob.weight': 's1.safetensors',
      'model.layers.1.self_attn.kv_a_proj_with_mqa.weight': 's1.safetensors',
      'model.layers.1.self_attn.wo.weight': 's1.safetensors',
      'model.layers.1.mlp.experts.0.gate_proj.weight': 's1.safetensors',
    }
    const evidence = createEvidenceFromFixtures({
      repoId: 'test/hetero-163',
      rawConfig: {
        model_type: 'llama',
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        vocab_size: 1024,
      },
      weightMap,
      tensorMeta: Object.fromEntries(Object.keys(weightMap).map(k => [k, { dtype: 'BF16', shape: [64, 64] }])),
    })
    const scene = compileModelScene(evidence)
    const graph = scene.blockGraph

    const attnNames = (graph.tensorBindingsByNodeId['attention'] ?? []).map(t => t.name)
    const ffnNames = (graph.tensorBindingsByNodeId['ffn'] ?? []).map(t => t.name)
    expect(Object.keys(graph.tensorBindingsByNodeId).some(k => k.includes('variant_'))).toBe(true)
    expect(attnNames).toContain('model.layers.0.self_attn.kv_a_proj_with_mqa.weight')
    expect(attnNames).toContain('model.layers.0.self_attn.wo.weight')
    expect(ffnNames).not.toContain('model.layers.0.self_attn.kv_a_proj_with_mqa.weight')
    expect(ffnNames).not.toContain('model.layers.0.self_attn.wo.weight')
    expect(ffnNames).toContain('model.layers.0.mlp.wi.weight')
    expect(ffnNames).toContain('model.layers.0.mlp.wo.weight')
    expect(graph.unmappedTensors).toContain('model.layers.0.mystery_adapter_blob.weight')
    expect(graph.tensorCoveragePct).toBeLessThan(100)

    // Enc-Dec with populated layerTensorsByIndex must not leak encoder tensors into decoder variant nodes
    const encDecMap: Record<string, string> = {
      'shared.weight': 's1.safetensors',
      'encoder.block.0.layer.0.SelfAttention.q.weight': 's1.safetensors',
      'encoder.block.0.layer.1.DenseReluDense.wi.weight': 's1.safetensors',
      'encoder.block.0.layer.1.DenseReluDense.wo.weight': 's1.safetensors',
      'encoder.block.1.layer.0.SelfAttention.q.weight': 's1.safetensors',
      'encoder.block.1.layer.1.DenseReluDense.wi.weight': 's1.safetensors',
      'decoder.block.0.layer.0.SelfAttention.q.weight': 's1.safetensors',
      'decoder.block.0.layer.1.EncDecAttention.q.weight': 's1.safetensors',
      'decoder.block.0.layer.2.DenseReluDense.wi.weight': 's1.safetensors',
    }
    const encDecEv = createEvidenceFromFixtures({
      repoId: 'test/encdec-163',
      rawConfig: {
        model_type: 't5',
        is_encoder_decoder: true,
        d_model: 128,
        d_ff: 256,
        num_layers: 2,
        num_decoder_layers: 2,
        num_heads: 4,
        vocab_size: 1024,
      },
      weightMap: encDecMap,
      tensorMeta: Object.fromEntries(Object.keys(encDecMap).map(k => [k, { dtype: 'BF16', shape: [64, 64] }])),
    })
    const encDecGraph = compileModelScene(encDecEv).blockGraph
    const decoderTower = encDecGraph.towers.find(t => t.id === 'tower_decoder' || t.role === 'decoder')
    expect(decoderTower).toBeDefined()
    const decoderIds = new Set(decoderTower!.nodeIds)
    const decoderBindings = Object.entries(encDecGraph.tensorBindingsByNodeId)
      .filter(([nodeId, bound]) => decoderIds.has(nodeId) && bound.length > 0)
    expect(decoderBindings.length).toBeGreaterThan(0)
    for (const [, bound] of decoderBindings) {
      for (const t of bound) {
        expect(t.name.startsWith('encoder.')).toBe(false)
      }
    }
  })
})
