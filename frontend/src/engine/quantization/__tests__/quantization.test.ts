import { describe, expect, it } from 'vitest'
import {
  DTYPE_BYTES,
  computeEffectiveQuantSummary,
  computeTensorBytes,
  getDtypeByGgmlId,
  getDtypeSpec,
  getScalarByteWidth,
  groupQuantizedTensors,
  inferQuantizationFromConfig,
  isQuantAuxTensorName,
  unpackLogicalWeightShape,
} from '../index'
import { mapTensorDetailed } from '../../../graph/mapping'
import { parseConfig, verifySpecAgainstTensors } from '../../spec'
import type { TensorInfo } from '../../../graph/types'

function makeTensor(
  name: string,
  shape: number[],
  dtype: string,
  bytes?: number | null
): TensorInfo {
  const numel = shape.reduce((a, b) => a * b, 1)
  const mapped = mapTensorDetailed(name)
  return {
    name,
    shape,
    dtype,
    numel,
    bytes: bytes !== undefined ? bytes : computeTensorBytes(dtype, numel),
    shard: 'model.safetensors',
    layer: mapped.layer,
    module: mapped.module,
    category: mapped.category,
    expert: mapped.expert,
    component: mapped.component,
    is_verified_shape: true,
  }
}

describe('canonical dtype registry (#192)', () => {
  it('supports scalar, sub-byte, complex, E8M0, and GGML block types with exact byte math', () => {
    expect(DTYPE_BYTES.BF16).toBe(2)
    expect(DTYPE_BYTES.F8_E8M0).toBe(1)
    expect(DTYPE_BYTES.COMPLEX64).toBe(8)
    expect(DTYPE_BYTES.COMPLEX128).toBe(16)
    expect(DTYPE_BYTES.FP4).toBeUndefined()
    expect(getScalarByteWidth('Q4_K')).toBeNull()
    expect(getScalarByteWidth('UNKNOWN_DTYPE')).toBeNull()
    expect(computeTensorBytes('UNKNOWN_DTYPE', 1024)).toBeNull()

    expect(computeTensorBytes('FP4', 1024)).toBe(512)
    expect(computeTensorBytes('NF4', 1024)).toBe(512)
    expect(computeTensorBytes('Q4_K', 256)).toBe(144)
    expect(computeTensorBytes('Q8_0', 64)).toBe(68)
    expect(computeTensorBytes('MXFP4', 32)).toBe(17)
    expect(getDtypeByGgmlId(12)?.name).toBe('Q4_K')
    expect(getDtypeSpec('float8_e4m3fn')?.name).toBe('F8_E4M3FN')
    expect(getDtypeSpec('Q4_K_M')?.name).toBe('Q4_K')
  })
})

describe('quantization config parsing (#192)', () => {
  it('parses BnB double-quant, GPTQ, AWQ, EXL2, HQQ, FP8 block 128x128, MXFP4, and compressed-tensors', () => {
    const bnb = inferQuantizationFromConfig({
      quantization_config: {
        load_in_4bit: true,
        bnb_4bit_quant_type: 'nf4',
        bnb_4bit_use_double_quant: true,
      },
    })
    expect(bnb).toMatchObject({ method: 'bitsandbytes_4bit', bits: 4, subType: 'nf4', doubleQuant: true })

    const gptq = inferQuantizationFromConfig({
      quantization_config: { quant_method: 'gptq', bits: 4, group_size: 128, desc_act: true, sym: false },
    })
    expect(gptq).toMatchObject({ method: 'gptq', bits: 4, groupSize: 128, descAct: true, sym: false })

    const awq = inferQuantizationFromConfig({
      quantization_config: { quant_method: 'awq', bits: 4, group_size: 128, version: 'gemm', zero_point: true },
    })
    expect(awq).toMatchObject({ method: 'awq', bits: 4, groupSize: 128, subType: 'gemm', sym: false })

    const exl2 = inferQuantizationFromConfig({
      quantization_config: { quant_method: 'exl2', bpw: 4.25, head_bits: 6 },
    })
    expect(exl2).toMatchObject({ method: 'exl2', bits: 4.25, subType: 'variable_bpw' })

    const hqq = inferQuantizationFromConfig({
      quantization_config: { quant_config: { weight_quant_params: { nbits: 4, group_size: 64, axis: 1 } } },
    })
    expect(hqq).toMatchObject({ method: 'hqq', bits: 4, groupSize: 64, subType: 'axis_1' })

    const fp8 = inferQuantizationFromConfig({
      quantization_config: { quant_method: 'fp8', weight_block_size: [128, 128] },
    })
    expect(fp8).toMatchObject({ method: 'fp8', bits: 8, subType: 'block_128x128', weightBlockSize: [128, 128] })

    const ct = inferQuantizationFromConfig({
      quantization_config: {
        quant_method: 'compressed-tensors',
        config_groups: {
          group_0: {
            targets: ['Linear'],
            weights: { num_bits: 4, type: 'int', strategy: 'group', group_size: 128 },
          },
        },
      },
    })
    expect(ct).toMatchObject({ method: 'compressed_tensors', bits: 4, groupSize: 128, subType: 'group' })
    expect(ct?.configGroups?.[0]).toMatchObject({ name: 'group_0', scheme: 'int4', numBits: 4, groupSize: 128 })
  })
})

describe('mapping, grouping, unpacking, effective bpw, and shape verification (#192)', () => {
  it('classifies quant aux tensors as quant_scale and maps packed weights to parent projections', () => {
    const auxNames = [
      'model.layers.0.self_attn.q_proj.qzeros',
      'model.layers.0.self_attn.q_proj.g_idx',
      'model.layers.0.self_attn.q_proj.scales',
      'model.layers.0.self_attn.q_proj.weight_scale_inv',
      'model.layers.0.self_attn.q_proj.absmax',
      'model.layers.0.self_attn.q_proj.quant_map',
      'model.layers.0.self_attn.q_proj.weight.quant_state.bitsandbytes__nf4',
      'model.layers.0.self_attn.q_proj.q_groups',
      'model.layers.0.self_attn.q_proj.q_invperm',
      'model.layers.0.self_attn.q_proj.q_scale_max',
      'model.layers.0.self_attn.q_proj.weight_amax',
      'model.layers.0.self_attn.q_proj.input_scale',
      'model.layers.0.self_attn.q_proj.activation_scale',
    ]
    for (const n of auxNames) {
      expect(isQuantAuxTensorName(n)).toBe(true)
      expect(mapTensorDetailed(n).category).toBe('quant_scale')
    }
    expect(mapTensorDetailed('model.layers.0.self_attn.q_proj.qweight').module).toBe('q_proj')
    expect(mapTensorDetailed('model.layers.0.self_attn.q_proj.q_weight').module).toBe('q_proj')
    expect(mapTensorDetailed('model.layers.0.self_attn.q_proj.W_q').module).toBe('q_proj')
  })

  it('unpacks GPTQ I32 qweight, verifies logical [out, in], computes effective bpw > 4.0, and lists unquantized layers', () => {
    const cfg = {
      model_type: 'llama',
      architectures: ['LlamaForCausalLM'],
      hidden_size: 256,
      intermediate_size: 512,
      num_hidden_layers: 1,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      vocab_size: 1024,
      quantization_config: { quant_method: 'gptq', bits: 4, group_size: 128, desc_act: true, sym: false },
    }
    // logical q_proj: [out=256, in=256] -> GPTQ qweight [in/8=32, out=256]
    const tensors: TensorInfo[] = [
      makeTensor('model.embed_tokens.weight', [1024, 256], 'BF16'),
      makeTensor('model.layers.0.input_layernorm.weight', [256], 'BF16'),
      makeTensor('model.layers.0.self_attn.q_proj.qweight', [32, 256], 'I32'),
      makeTensor('model.layers.0.self_attn.q_proj.qzeros', [2, 32], 'I32'),
      makeTensor('model.layers.0.self_attn.q_proj.scales', [2, 256], 'F16'),
      makeTensor('model.layers.0.self_attn.q_proj.g_idx', [256], 'I32'),
      makeTensor('model.layers.0.self_attn.k_proj.qweight', [32, 128], 'I32'),
      makeTensor('model.layers.0.self_attn.k_proj.scales', [2, 128], 'F16'),
    ]

    const groups = groupQuantizedTensors(tensors, cfg)
    const qGroup = groups.find(g => g.basePath.endsWith('q_proj'))!
    const unpacked = unpackLogicalWeightShape(qGroup, cfg)
    expect(unpacked?.logicalShape).toEqual([256, 256])

    const summary = computeEffectiveQuantSummary(tensors, cfg)!
    expect(summary.quantizedLayerCount).toBe(2)
    expect(summary.effectiveBitsPerWeight).toBeGreaterThan(4.0)
    expect(summary.effectiveBitsPerWeight).toBeLessThan(5.0)
    expect(summary.unquantizedLayers).toContain('model.embed_tokens')
    expect(summary.unquantizedLayers).toContain('model.layers.0.input_layernorm')

    // verifySpecAgainstTensors should accept valid unpacked GPTQ q_proj and flag mismatched k_proj
    const spec = parseConfig(cfg, 'test/gptq-mini')
    const okRes = verifySpecAgainstTensors(spec, tensors)
    expect(okRes.issues.filter(i => i.code === 'attn_proj_shape')).toEqual([])

    const badTensors = tensors.map(t =>
      t.name.endsWith('q_proj.qweight') ? makeTensor(t.name, [16, 256], 'I32') : t
    )
    const badRes = verifySpecAgainstTensors(parseConfig(cfg, 'test/gptq-bad'), badTensors)
    expect(badRes.issues.some(i => i.code === 'attn_proj_shape')).toBe(true)

    // Quant aux tensors must NOT inflate verified_params
    const qweightOnly = makeTensor('model.layers.0.self_attn.q_proj.qweight', [32, 256], 'I32')
    expect(okRes.verified_params).toBe(
      1024 * 256 + 256 + qweightOnly.numel! + 32 * 128
    )
  })

  it('handles AWQ GEMM, EXL2, HQQ, BnB NF4, MXFP4, and FP8 128x128 block scales', () => {
    const awqCfg = { quantization_config: { quant_method: 'awq', bits: 4, group_size: 128, version: 'gemm' } }
    const awqTensors = [
      makeTensor('model.layers.0.self_attn.q_proj.qweight', [256, 32], 'I32'),
      makeTensor('model.layers.0.self_attn.q_proj.qzeros', [2, 32], 'I32'),
      makeTensor('model.layers.0.self_attn.q_proj.scales', [2, 256], 'F16'),
    ]
    const awqSummary = computeEffectiveQuantSummary(awqTensors, awqCfg)!
    expect(awqSummary.groups[0].logicalShape).toEqual([256, 256])

    const fp8Tensors = [
      makeTensor('model.layers.0.mlp.gate_proj.weight', [256, 512], 'F8_E4M3FN'),
      makeTensor('model.layers.0.mlp.gate_proj.weight_scale_inv', [2, 4], 'F32'),
    ]
    const fp8Summary = computeEffectiveQuantSummary(fp8Tensors)!
    expect(fp8Summary.info.method).toBe('fp8')
    expect(fp8Summary.info.weightBlockSize).toEqual([128, 128])
    expect(fp8Summary.effectiveBitsPerWeight).toBeCloseTo(8.0, 1)

    const bnbTensors = [
      makeTensor('model.layers.0.mlp.down_proj.weight', [131072, 1], 'U8'),
      makeTensor('model.layers.0.mlp.down_proj.weight.absmax', [4096], 'F32'),
      makeTensor('model.layers.0.mlp.down_proj.weight.quant_map', [16], 'F32'),
      makeTensor('model.layers.0.mlp.down_proj.weight.quant_state.bitsandbytes__nf4', [1], 'U8'),
    ]
    const bnbSummary = computeEffectiveQuantSummary(bnbTensors)!
    expect(bnbSummary.info.method).toBe('bitsandbytes_4bit')
    expect(bnbSummary.groups[0].logicalShape).toEqual([262144])

    const exl2Tensors = [
      makeTensor('model.layers.0.self_attn.v_proj.q_weight', [1024], 'I32'),
      makeTensor('model.layers.0.self_attn.v_proj.q_invperm', [64], 'I16'),
      makeTensor('model.layers.0.self_attn.v_proj.q_groups', [16], 'I16'),
      makeTensor('model.layers.0.self_attn.v_proj.q_scale_max', [8], 'F16'),
    ]
    const exl2Summary = computeEffectiveQuantSummary(exl2Tensors)!
    expect(exl2Summary.info.method).toBe('exl2')
    expect(exl2Summary.groups[0].logicalShape).toBeNull()

    const hqqTensors = [
      makeTensor('model.layers.0.self_attn.o_proj.W_q', [2048], 'U8'),
      makeTensor('model.layers.0.self_attn.o_proj.meta', [64], 'F16'),
    ]
    const hqqSummary = computeEffectiveQuantSummary(hqqTensors)!
    expect(hqqSummary.info.method).toBe('hqq')

    const mxfp4Tensors = [
      makeTensor('model.layers.0.mlp.up_proj.weight', [256, 128], 'U8'),
      makeTensor('model.layers.0.mlp.up_proj.weight_scale', [256, 8], 'F8_E8M0'),
    ]
    const mxfp4Summary = computeEffectiveQuantSummary(mxfp4Tensors)!
    expect(mxfp4Summary.info.method).toBe('mxfp4')
    expect(mxfp4Summary.groups[0].logicalShape).toEqual([256, 256])
  })

  it('reports null effective bpw when a tensor dtype is unknown instead of assuming 2 B/elem', () => {
    const tensors = [
      makeTensor('model.layers.0.self_attn.q_proj.weight', [128, 128], 'MYSTERY_FMT'),
      makeTensor('model.layers.0.self_attn.q_proj.weight_scale', [1, 1], 'F32'),
    ]
    const summary = computeEffectiveQuantSummary(tensors)!
    expect(summary.hasUnknownDtypeBytes).toBe(true)
    expect(summary.effectiveBitsPerWeight).toBeNull()
  })
})
