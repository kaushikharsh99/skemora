import { afterEach, describe, expect, it } from 'vitest'
import {
  MAX_HEADER_BYTES,
  detectDiffusersSingleFileCheckpoint,
  ggufFormatReader,
  onnxFormatReader,
  pytorchZipFormatReader,
  tfliteFormatReader,
} from '../index'
import { parseSafePickle, UnsafePickleError } from '../pytorch/safePickle'
import { parseCoreMlPackageManifest, parseDcpMetadata } from '../edgeAndDist/reader'
import { buildRepoDiscoveryPlan } from '../../graph/discovery'
import {
  MAX_HEADER_BYTES as LOCAL_CAP,
  clearLocalCheckpoints,
  getLocalCheckpoint,
  registerLocalCheckpointFiles,
} from '../../engine/structural/localCheckpoint'

const ENC = new TextEncoder()

function toFile(bytes: Uint8Array, name: string): File {
  const copy = new Uint8Array(bytes.byteLength)
  copy.set(bytes)
  return new File([copy.buffer], name)
}

function concat(...parts: Uint8Array[]): Uint8Array {
  const total = parts.reduce((s, p) => s + p.byteLength, 0)
  const out = new Uint8Array(total)
  let off = 0
  for (const p of parts) {
    out.set(p, off)
    off += p.byteLength
  }
  return out
}

function u8(...bytes: number[]): Uint8Array {
  return new Uint8Array(bytes)
}

function u16LE(v: number): Uint8Array {
  const b = new Uint8Array(2)
  new DataView(b.buffer).setUint16(0, v, true)
  return b
}

function u32LE(v: number): Uint8Array {
  const b = new Uint8Array(4)
  new DataView(b.buffer).setUint32(0, v, true)
  return b
}

function u64LE(v: number): Uint8Array {
  const b = new Uint8Array(8)
  new DataView(b.buffer).setBigUint64(0, BigInt(v), true)
  return b
}

function ggufStr(s: string): Uint8Array {
  const raw = ENC.encode(s)
  return concat(u64LE(raw.byteLength), raw)
}

function buildSyntheticGguf(tensors: Array<{ name: string; dims: number[]; typeId: number; offset: number }>, includeMeta = true): Uint8Array {
  const kvParts: Uint8Array[] = []
  let kvCount = 0
  if (includeMeta) {
    const pushKvStr = (k: string, v: string) => { kvParts.push(ggufStr(k), u32LE(8), ggufStr(v)); kvCount++ }
    const pushKvU32 = (k: string, v: number) => { kvParts.push(ggufStr(k), u32LE(4), u32LE(v)); kvCount++ }
    pushKvStr('general.architecture', 'llama')
    pushKvStr('general.name', 'MiniLlama-GGUF')
    pushKvU32('llama.block_count', 2)
    pushKvU32('llama.embedding_length', 256)
    pushKvU32('llama.attention.head_count', 4)
    pushKvU32('llama.attention.head_count_kv', 2)
    pushKvU32('llama.feed_forward_length', 512)
    // tokenizer.ggml.tokens array of 2 strings (skipped cheaply while counting vocab=2)
    kvParts.push(ggufStr('tokenizer.ggml.tokens'), u32LE(9), u32LE(8), u64LE(2), ggufStr('<a>'), ggufStr('<b>'))
    kvCount++
  }
  const tensorParts: Uint8Array[] = []
  for (const t of tensors) {
    tensorParts.push(ggufStr(t.name), u32LE(t.dims.length))
    for (const d of t.dims) tensorParts.push(u64LE(d))
    tensorParts.push(u32LE(t.typeId), u64LE(t.offset))
  }
  return concat(ENC.encode('GGUF'), u32LE(3), u64LE(tensors.length), u64LE(kvCount), ...kvParts, ...tensorParts)
}

function varint(n: number): Uint8Array {
  const out: number[] = []
  let x = n >>> 0
  while (x >= 0x80) {
    out.push((x & 0x7f) | 0x80)
    x >>>= 7
  }
  out.push(x)
  return new Uint8Array(out)
}

function pbFieldVarint(field: number, val: number): Uint8Array {
  return concat(varint((field << 3) | 0), varint(val))
}

function pbFieldBytes(field: number, payload: Uint8Array): Uint8Array {
  return concat(varint((field << 3) | 2), varint(payload.byteLength), payload)
}

function pbFieldStr(field: number, s: string): Uint8Array {
  return pbFieldBytes(field, ENC.encode(s))
}

function buildSyntheticOnnx(): Uint8Array {
  const initW = concat(
    pbFieldVarint(1, 256),
    pbFieldVarint(1, 128),
    pbFieldVarint(2, 10), // F16
    pbFieldStr(8, 'w_proj'),
    pbFieldVarint(14, 1), // EXTERNAL
    pbFieldBytes(13, concat(pbFieldStr(1, 'location'), pbFieldStr(2, 'model.onnx.data')))
  )
  const node1 = concat(pbFieldStr(1, 'x'), pbFieldStr(1, 'w_proj'), pbFieldStr(2, 'h1'), pbFieldStr(3, 'mm1'), pbFieldStr(4, 'MatMul'))
  const node2 = concat(pbFieldStr(1, 'h1'), pbFieldStr(2, 'h2'), pbFieldStr(3, 'add1'), pbFieldStr(4, 'Add'))
  const node3 = concat(pbFieldStr(1, 'h2'), pbFieldStr(2, 'y'), pbFieldStr(3, 'relu1'), pbFieldStr(4, 'Relu'))
  const graph = concat(
    pbFieldBytes(1, node1),
    pbFieldBytes(1, node2),
    pbFieldBytes(1, node3),
    pbFieldStr(2, 'mini_mlp'),
    pbFieldBytes(5, initW)
  )
  const opset = concat(pbFieldStr(1, ''), pbFieldVarint(2, 17))
  return concat(pbFieldVarint(1, 8), pbFieldStr(2, 'skemora-test'), pbFieldBytes(7, graph), pbFieldBytes(8, opset))
}

function buildStoredZip(files: Array<{ name: string; data: Uint8Array }>): Uint8Array {
  const localParts: Uint8Array[] = []
  const cdParts: Uint8Array[] = []
  let offset = 0
  for (const f of files) {
    const nameBytes = ENC.encode(f.name)
    const lh = concat(
      u32LE(0x04034b50),
      u16LE(20),
      u16LE(0),
      u16LE(0), // stored
      u16LE(0),
      u16LE(0),
      u32LE(0),
      u32LE(f.data.byteLength),
      u32LE(f.data.byteLength),
      u16LE(nameBytes.byteLength),
      u16LE(0),
      nameBytes,
      f.data
    )
    const cd = concat(
      u32LE(0x02014b50),
      u16LE(20),
      u16LE(20),
      u16LE(0),
      u16LE(0),
      u16LE(0),
      u16LE(0),
      u32LE(0),
      u32LE(f.data.byteLength),
      u32LE(f.data.byteLength),
      u16LE(nameBytes.byteLength),
      u16LE(0),
      u16LE(0),
      u16LE(0),
      u16LE(0),
      u32LE(0),
      u32LE(offset),
      nameBytes
    )
    localParts.push(lh)
    cdParts.push(cd)
    offset += lh.byteLength
  }
  const cdBytes = concat(...cdParts)
  const eocd = concat(
    u32LE(0x06054b50),
    u16LE(0),
    u16LE(0),
    u16LE(files.length),
    u16LE(files.length),
    u32LE(cdBytes.byteLength),
    u32LE(offset),
    u16LE(0)
  )
  return concat(...localParts, cdBytes, eocd)
}

function pklShortStr(s: string): Uint8Array {
  const b = ENC.encode(s)
  return concat(u8(0x8c, b.byteLength), b)
}

function buildSafeTorchPickle(): Uint8Array {
  // OrderedDict([('blk.0.weight', _rebuild_tensor_v2(('storage', FloatStorage, '0', 'cpu', 2048), 0, (64, 32), (32, 1), False, OrderedDict()))])
  const p = concat(
    u8(0x80, 0x02), // PROTO 2
    u8(0x63), ENC.encode('collections\nOrderedDict\n'), // GLOBAL OrderedDict
    u8(0x29), u8(0x52), // EMPTY_TUPLE, REDUCE -> OrderedDict()
    u8(0x28), // MARK
    pklShortStr('blk.0.weight'),
    u8(0x63), ENC.encode('torch._utils\n_rebuild_tensor_v2\n'),
    u8(0x28), // MARK args
    // storage persistent ID
    u8(0x28),
    pklShortStr('storage'),
    u8(0x63), ENC.encode('torch\nFloatStorage\n'),
    pklShortStr('0'),
    pklShortStr('cpu'),
    u8(0x4d), u16LE(2048),
    u8(0x74), // TUPLE
    u8(0x51), // BINPERSID
    u8(0x4b, 0), // offset = 0
    u8(0x4b, 64), u8(0x4b, 32), u8(0x86), // shape (64, 32)
    u8(0x4b, 32), u8(0x4b, 1), u8(0x86), // stride (32, 1)
    u8(0x89), // requires_grad = False
    u8(0x7d), // backward_hooks = {}
    u8(0x74), // TUPLE args
    u8(0x52), // REDUCE _rebuild_tensor_v2
    u8(0x75), // SETITEMS
    u8(0x2e) // STOP
  )
  return p
}

function buildMinimalTflite(): Uint8Array {
  // Hand-assembled minimal TFL3 FlatBuffer: root table with version=3, 1 subgraph, 1 tensor ('input', [1, 16], F32)
  const buf = new Uint8Array(256)
  const dv = new DataView(buf.buffer)
  // Header: root table offset at 0 = 24, magic 'TFL3' at 4..7
  dv.setUint32(0, 24, true)
  buf.set(ENC.encode('TFL3'), 4)
  // Root vtable at 8 (size=12, tableLen=12, fields: version=4, opcodes=0, subgraphs=8, desc=0)
  dv.setUint16(8, 12, true)
  dv.setUint16(10, 12, true)
  dv.setUint16(12, 4, true)
  dv.setUint16(14, 0, true)
  dv.setUint16(16, 8, true)
  dv.setUint16(18, 0, true)
  // Root table at 24
  dv.setInt32(24, 24 - 8, true)
  dv.setUint32(28, 3, true) // version = 3
  dv.setUint32(32, 40 - 32, true) // subgraphs vector at 40
  // Subgraphs vector at 40 (len=1, ref -> 48)
  dv.setUint32(40, 1, true)
  dv.setUint32(44, 60 - 44, true) // subgraph table at 60
  // Subgraph vtable at 48 (size=6, tableLen=8, field0=4)
  dv.setUint16(48, 6, true)
  dv.setUint16(50, 8, true)
  dv.setUint16(52, 4, true)
  // Subgraph table at 60
  dv.setInt32(60, 60 - 48, true)
  dv.setUint32(64, 72 - 64, true) // tensors vector at 72
  // Tensors vector at 72 (len=1, ref -> 96)
  dv.setUint32(72, 1, true)
  dv.setUint32(76, 96 - 76, true)
  // Tensor vtable at 80 (size=12, tableLen=16, f0 shape=4, f1 type=8, f2=0, f3 name=12)
  dv.setUint16(80, 12, true)
  dv.setUint16(82, 16, true)
  dv.setUint16(84, 4, true)
  dv.setUint16(86, 8, true)
  dv.setUint16(88, 0, true)
  dv.setUint16(90, 12, true)
  // Tensor table at 96
  dv.setInt32(96, 96 - 80, true)
  dv.setUint32(100, 120 - 100, true) // shape vec at 120
  buf[104] = 0 // F32
  dv.setUint32(108, 136 - 108, true) // name str at 136
  // Shape vector at 120: [1, 16]
  dv.setUint32(120, 2, true)
  dv.setInt32(124, 1, true)
  dv.setInt32(128, 16, true)
  // Name string at 136: 'input'
  dv.setUint32(136, 5, true)
  buf.set(ENC.encode('input'), 140)
  return buf
}

afterEach(() => {
  clearLocalCheckpoints()
})

describe('multi-format checkpoint parsers (#191)', () => {
  it('enforces a single unified MAX_HEADER_BYTES cap across modules', () => {
    expect(LOCAL_CAP).toBe(MAX_HEADER_BYTES)
    expect(MAX_HEADER_BYTES).toBe(100 * 1024 * 1024)
  })

  it('parses GGUF v3 headers with full tensor info table, GGML quant types, and multi-shard detection', async () => {
    const s1 = buildSyntheticGguf([
      { name: 'blk.0.attn_q.weight', dims: [256, 256], typeId: 12, offset: 0 }, // Q4_K
      { name: 'token_embd.weight', dims: [256, 2], typeId: 1, offset: 144 }, // F16
    ])
    const s2 = buildSyntheticGguf([
      { name: 'blk.1.attn_q.weight', dims: [256, 256], typeId: 8, offset: 0 }, // Q8_0
    ], false)
    const f1 = toFile(s1, 'demo-00001-of-00003.gguf')
    const f2 = toFile(s2, 'demo-00002-of-00003.gguf')
    const res = await ggufFormatReader.readFiles([f1, f2])
    expect(res.format).toBe('gguf')
    expect(res.rawConfig).toMatchObject({ model_type: 'llama', hidden_size: 256, num_hidden_layers: 2, vocab_size: 2 })
    expect(res.tensorMeta['blk.0.attn_q.weight']).toEqual({ shape: [256, 256], dtype: 'Q4_K' })
    expect(res.tensorBytes?.['blk.0.attn_q.weight']).toBe(256 * 144)
    expect(res.tensorMeta['token_embd.weight']).toEqual({ shape: [2, 256], dtype: 'F16' }) // reversed row-major
    expect(res.tensorMeta['blk.1.attn_q.weight']).toEqual({ shape: [256, 256], dtype: 'Q8_0' })
    expect(res.missingShards).toEqual(['demo-00003-of-00003.gguf'])
    expect(res.quantMeta?.method).toBe('ggml')
  })

  it('decodes ONNX Protobuf DAG, opset, initializers, and external data refs', async () => {
    const buf = buildSyntheticOnnx()
    const res = await onnxFormatReader.readFiles([toFile(buf, 'mini.onnx')])
    expect(res.format).toBe('onnx')
    expect(res.graphIr?.opsetVersion).toBe(17)
    expect(res.graphIr?.nodes.map(n => n.opType)).toEqual(['MatMul', 'Add', 'Relu'])
    expect(res.graphIr?.edges.length).toBe(2)
    expect(res.tensorMeta['w_proj']).toEqual({ shape: [256, 128], dtype: 'F16' })
    expect(res.graphIr?.externalDataRefs?.[0]).toMatchObject({ tensor: 'w_proj', location: 'model.onnx.data' })
  })

  it('reads safe PyTorch ZIP state_dict via allowlist VM and registers local checkpoint bundle', async () => {
    const zipBytes = buildStoredZip([
      { name: 'archive/data.pkl', data: buildSafeTorchPickle() },
      { name: 'archive/version', data: ENC.encode('3') },
      { name: 'archive/code/__torch__.py', data: ENC.encode('# ignored') },
    ])
    const file = toFile(zipBytes, 'mini.pt')
    const res = await pytorchZipFormatReader.readFiles([file])
    expect(res.format).toBe('pytorch_zip')
    expect(res.tensorMeta['blk.0.weight']).toEqual({ shape: [64, 32], dtype: 'F32' })
    expect(res.tensorBytes?.['blk.0.weight']).toBe(64 * 32 * 4)
    expect(res.unverifiedMetadata['pytorch.format_version']).toBe('3')
    expect(res.unverifiedMetadata['pytorch.torchscript_code_files']).toBe('1')

    const localId = await registerLocalCheckpointFiles([file])
    const bundle = getLocalCheckpoint(localId)
    expect(bundle?.format).toBe('pytorch_zip')
    expect(bundle?.inventory.tensors[0].shape).toEqual([64, 32])
  })

  it('SECURITY: aborts malicious os.system and builtins.eval pickle REDUCE opcodes with zero execution', () => {
    const evilOs = concat(
      u8(0x80, 0x02),
      u8(0x63), ENC.encode('os\nsystem\n'),
      pklShortStr('echo PWNED'),
      u8(0x85), // TUPLE1
      u8(0x52), // REDUCE
      u8(0x2e)
    )
    expect(() => parseSafePickle(evilOs)).toThrow(UnsafePickleError)

    const evilEval = concat(
      u8(0x80, 0x04),
      pklShortStr('builtins'),
      pklShortStr('eval'),
      u8(0x93), // STACK_GLOBAL
      pklShortStr('1+1'),
      u8(0x85),
      u8(0x52),
      u8(0x2e)
    )
    expect(() => parseSafePickle(evilEval)).toThrow(UnsafePickleError)
  })

  it('parses TFLite TFL3 headers, CoreML Manifest, DCP .metadata, and Diffusers single-file detection', async () => {
    const tf = await tfliteFormatReader.readFiles([toFile(buildMinimalTflite(), 'mini.tflite')])
    expect(tf.format).toBe('tflite')
    expect(tf.tensorMeta['input']).toEqual({ shape: [1, 16], dtype: 'F32' })
    expect(tf.unverifiedMetadata['tflite.schema_version']).toBe('3')

    const cm = parseCoreMlPackageManifest(JSON.stringify({ fileFormatVersion: '1.0.0', rootModelIdentifier: 'abc', itemInfoEntries: { a: {} } }))
    expect(cm.unverifiedMetadata['coreml.file_format_version']).toBe('1.0.0')

    const dcpJson = parseDcpMetadata('.metadata', JSON.stringify({
      state_dict_metadata: { 'layer.0.weight': { size: [128, 64], properties: { dtype: 'torch.bfloat16' } } },
    }))
    expect(dcpJson.tensorMeta['layer.0.weight']).toEqual({ shape: [128, 64], dtype: 'BFLOAT16' })

    const dcpBin = parseDcpMetadata('.metadata', 'BINARY_PICKLE_BYTES')
    expect(dcpBin.warnings.length).toBeGreaterThan(0)

    const single = detectDiffusersSingleFileCheckpoint([
      'model.diffusion_model.double_blocks.0.img_attn.qkv.weight',
      'first_stage_model.encoder.conv_in.weight',
    ])
    expect(single).toEqual({ isSingleFile: true, variant: 'flux_or_dit', components: ['diffusion_model', 'vae'] })
  })

  it('exposes alternate format artifacts in discovery without double-counting mirror weights', () => {
    const plan = buildRepoDiscoveryPlan([
      { path: 'config.json', type: 'file' },
      { path: 'model.safetensors', type: 'file' },
      { path: 'onnx/model.onnx', type: 'file' },
      { path: 'coreml/Manifest.json', type: 'file' },
      { path: 'model-q4_k_m.gguf', type: 'file' },
      { path: 'pytorch_model.bin', type: 'file' },
      { path: 'optimizer.pt', type: 'file' },
    ])
    expect(plan.weightSources).toHaveLength(1)
    expect(plan.weightSources[0].path).toBe('model.safetensors')
    expect(plan.alternateWeightSources?.map(a => a.path)).toEqual([
      'coreml/Manifest.json',
      'model-q4_k_m.gguf',
      'onnx/model.onnx',
      'pytorch_model.bin',
    ])
  })
})
