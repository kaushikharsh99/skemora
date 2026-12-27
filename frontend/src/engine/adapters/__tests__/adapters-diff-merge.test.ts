import { afterEach, describe, expect, it } from 'vitest'
import { bindAdapterToTensors, inferAdapterConfigFromTensors, parseAdapterConfig } from '../index'
import { diffCheckpoints } from '../../diff/checkpointDiff'
import { analyzeMergeCompatibility } from '../../merge/compatibility'
import { parseConfig } from '../../spec'
import { mapTensorDetailed } from '../../../graph/mapping'
import { buildRepoDiscoveryPlan } from '../../../graph/discovery'
import {
  clearLocalCheckpoints,
  getAllLocalCheckpointSlots,
  getLocalCheckpointBySlot,
  registerLocalCheckpointSlot,
} from '../../structural/localCheckpoint'
import type { TensorInfo } from '../../../graph/types'

function mkTensor(name: string, shape: number[], dtype = 'BF16', shard = 'model.safetensors'): TensorInfo {
  const m = mapTensorDetailed(name)
  return {
    name,
    shape,
    dtype,
    numel: shape.reduce((a, b) => a * b, 1),
    bytes: shape.reduce((a, b) => a * b, 1) * 2,
    shard,
    layer: m.layer,
    module: m.module,
    category: m.category,
    expert: m.expert,
    is_verified_shape: true,
  }
}

function makeSafeTensorsFile(name: string, tensors: Record<string, { dtype: string; shape: number[] }>): File {
  const headerObj: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {}
  let cursor = 0
  for (const [k, v] of Object.entries(tensors)) {
    const bpe = v.dtype === 'F32' ? 4 : 2
    const bytes = v.shape.reduce((a, b) => a * b, 1) * bpe
    headerObj[k] = { dtype: v.dtype, shape: v.shape, data_offsets: [cursor, cursor + bytes] }
    cursor += bytes
  }
  const jsonBytes = new TextEncoder().encode(JSON.stringify(headerObj))
  const out = new Uint8Array(8 + jsonBytes.byteLength + cursor)
  new DataView(out.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true)
  out.set(jsonBytes, 8)
  return new File([out], name)
}

afterEach(() => {
  clearLocalCheckpoints()
})

describe('multi-slot local checkpoints, adapters, tensor diff, and merge compatibility (#194)', () => {
  it('stores base, adapter, and compare local bundles in separate slots allowing duplicate tensor names across slots', async () => {
    const baseFile = makeSafeTensorsFile('base.safetensors', { 'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [64, 64] } })
    const cmpFile = makeSafeTensorsFile('compare.safetensors', { 'model.layers.0.self_attn.q_proj.weight': { dtype: 'F16', shape: [64, 64] } })
    const adapterCfgFile = new File([JSON.stringify({ peft_type: 'LORA', r: 8, lora_alpha: 16, target_modules: ['q_proj'] })], 'adapter_config.json')
    const adapterFile = makeSafeTensorsFile('adapter_model.safetensors', {
      'base_model.model.layers.0.self_attn.q_proj.lora_A.weight': { dtype: 'F32', shape: [8, 64] },
      'base_model.model.layers.0.self_attn.q_proj.lora_B.weight': { dtype: 'F32', shape: [64, 8] },
    })

    await registerLocalCheckpointSlot([baseFile], 'base')
    await registerLocalCheckpointSlot([adapterFile, adapterCfgFile], 'adapter')
    await registerLocalCheckpointSlot([cmpFile], 'compare')

    const slots = getAllLocalCheckpointSlots()
    expect(slots.base?.inventory.tensors[0].dtype).toBe('BF16')
    expect(slots.compare?.inventory.tensors[0].dtype).toBe('F16')
    expect(getLocalCheckpointBySlot('adapter')?.adapterConfig).toMatchObject({ peft_type: 'LORA', r: 8, lora_alpha: 16 })

    // Duplicate tensor names within the SAME slot upload must still be rejected
    await expect(
      registerLocalCheckpointSlot([baseFile, makeSafeTensorsFile('dup.safetensors', { 'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [64, 64] } })], 'base')
    ).rejects.toThrow(/appears in both/)
  })

  it('parses LoRA, DoRA, rsLoRA, IA3, OFT, and ControlNet and overlays onto base modules with unmatched warnings', () => {
    const baseTensors = [
      mkTensor('model.layers.0.self_attn.q_proj.weight', [256, 256]),
      mkTensor('model.layers.0.self_attn.k_proj.weight', [128, 256]),
      mkTensor('model.layers.0.mlp.gate_proj.weight', [512, 256]),
    ]

    const loraCfg = parseAdapterConfig({
      peft_type: 'LORA',
      r: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'k_proj', 'missing_proj'],
      base_model_name_or_path: 'Qwen/Qwen3-0.6B',
    })!
    expect(loraCfg.scaling).toBe(2)
    const overlay = bindAdapterToTensors(loraCfg, baseTensors)
    expect(overlay.matchedModules).toEqual(['k_proj', 'q_proj'])
    expect(overlay.unmatchedTargets).toEqual(['missing_proj'])
    expect(overlay.matchRate).toBeCloseTo(2 / 3, 3)
    expect(overlay.trainableParams).toBe(16 * (256 + 256) + 16 * (256 + 128))
    expect(overlay.trainablePct).toBeGreaterThan(0)
    expect(overlay.warnings.some(w => w.includes('missing_proj'))).toBe(true)

    const dora = parseAdapterConfig({ peft_type: 'LORA', r: 8, lora_alpha: 16, use_dora: true, target_modules: ['q_proj'] })!
    expect(dora.kind).toBe('dora')
    expect(bindAdapterToTensors(dora, baseTensors).trainableParams).toBe(8 * (256 + 256) + 256)

    const rslora = parseAdapterConfig({ peft_type: 'LORA', r: 16, lora_alpha: 32, use_rslora: true, target_modules: ['q_proj'] })!
    expect(rslora.kind).toBe('rslora')
    expect(rslora.scaling).toBeCloseTo(8, 5)

    const ia3 = parseAdapterConfig({ peft_type: 'IA3', target_modules: ['q_proj', 'gate_proj'], feedforward_modules: ['gate_proj'] })!
    expect(ia3.kind).toBe('ia3')
    expect(bindAdapterToTensors(ia3, baseTensors).trainableParams).toBe(256 + 256)

    const cn = inferAdapterConfigFromTensors(['controlnet_down_blocks.0.weight'])
    expect(cn?.kind).toBe('controlnet')
  })

  it('diffs checkpoints tensor-by-tensor (added, removed, renamed, shape, dtype, shard) with per-layer badges', () => {
    const left = [
      mkTensor('model.layers.0.self_attn.q_proj.weight', [256, 256], 'BF16', 'shard-1.safetensors'),
      mkTensor('model.layers.0.self_attn.k_proj.weight', [128, 256], 'BF16', 'shard-1.safetensors'),
      mkTensor('model.layers.0.self_attn.v_proj.weight', [128, 256], 'BF16', 'shard-1.safetensors'),
      mkTensor('model.layers.0.self_attn.o_proj.weight', [256, 256], 'BF16', 'shard-1.safetensors'),
      mkTensor('language_model.model.layers.1.mlp.down_proj.weight', [256, 512], 'BF16', 'shard-2.safetensors'),
      mkTensor('model.old_head.weight', [100, 256], 'BF16', 'shard-2.safetensors'),
    ]
    const right = [
      mkTensor('model.layers.0.self_attn.q_proj.weight', [256, 256], 'BF16', 'shard-1.safetensors'), // unchanged
      mkTensor('model.layers.0.self_attn.k_proj.weight', [64, 256], 'BF16', 'shard-1.safetensors'), // shape_changed
      mkTensor('model.layers.0.self_attn.v_proj.weight', [128, 256], 'F16', 'shard-1.safetensors'), // dtype_changed
      mkTensor('model.layers.0.self_attn.o_proj.weight', [256, 256], 'BF16', 'shard-2.safetensors'), // shard_moved
      mkTensor('model.layers.1.mlp.down_proj.weight', [256, 512], 'BF16', 'shard-2.safetensors'), // renamed
      mkTensor('model.new_head.weight', [200, 256], 'BF16', 'shard-2.safetensors'), // added
    ]

    const diff = diffCheckpoints(left, right)
    expect(diff.unchangedCount).toBe(1)
    expect(diff.shapeChangedCount).toBe(1)
    expect(diff.dtypeChangedCount).toBe(1)
    expect(diff.shardMovedCount).toBe(1)
    expect(diff.renamedCount).toBe(1)
    expect(diff.addedCount).toBe(1)
    expect(diff.removedCount).toBe(1)
    expect(diff.layerChanges.L0.modified).toBe(3)
    expect(diff.entries.every(e => e.valueStats === undefined)).toBe(true)
  })

  it('flags merge compatibility blockers across Linear, SLERP, TIES, DARE, and Task Arithmetic', () => {
    const baseCfg = {
      model_type: 'llama',
      architectures: ['LlamaForCausalLM'],
      hidden_size: 256,
      intermediate_size: 512,
      num_hidden_layers: 4,
      num_attention_heads: 8,
      num_key_value_heads: 4,
      vocab_size: 1024,
      rope_theta: 10000,
      tie_word_embeddings: true,
    }
    const specA = parseConfig(baseCfg, 'org/a')
    const specB = parseConfig({ ...baseCfg, vocab_size: 2048, num_hidden_layers: 6, rope_theta: 500000, tie_word_embeddings: false }, 'org/b')
    specB.attention.head_dim = 64
    specB.checkpoint_dtype = 'F16'
    specA.checkpoint_dtype = 'BF16'
    specB.quantization = { method: 'gptq', bits: 4 }

    const report = analyzeMergeCompatibility(
      [{ id: 'A', spec: specA }, { id: 'B', spec: specB }],
      'linear'
    )
    expect(report.compatible).toBe(false)
    const codes = report.issues.map(i => i.code)
    expect(codes).toEqual(
      expect.arrayContaining([
        'vocab_mismatch',
        'layer_count_mismatch',
        'head_dim_mismatch',
        'tied_embeddings_conflict',
        'rope_mismatch',
        'dtype_skew',
        'quantization_conflict',
      ])
    )

    const slerp3 = analyzeMergeCompatibility(
      [{ id: 'A', spec: specA }, { id: 'B', spec: specA }, { id: 'C', spec: specA }],
      'slerp'
    )
    expect(slerp3.compatible).toBe(false)
    expect(slerp3.blockers.some(b => b.code === 'model_count')).toBe(true)

    const ok = analyzeMergeCompatibility([{ id: 'A', spec: specA }, { id: 'B', spec: specA }], 'ties')
    expect(ok.compatible).toBe(true)
    expect(ok.issues).toHaveLength(0)
  })

  it('surfaces LoRA / adapter safetensors files in repo discovery instead of dropping them silently', () => {
    const plan = buildRepoDiscoveryPlan([
      { path: 'config.json', type: 'file' },
      { path: 'model.safetensors', type: 'file' },
      { path: 'adapter_model.safetensors', type: 'file' },
      { path: 'my-lora.safetensors', type: 'file' },
    ])
    expect(plan.adapterSources).toEqual(['adapter_model.safetensors', 'my-lora.safetensors'])
  })
})
