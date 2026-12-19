import { afterEach, describe, expect, it } from 'vitest'
import { loadModelEvidence } from '../../modular/evidence/loader'
import { clearApiCache, fetchCompiledScene, fetchModelInventory, generateDiagramSvg } from '../../shared/api/api'
import { clearLocalCheckpoints, getLocalCheckpoint, registerLocalCheckpointFiles } from './localCheckpoint'

function shard(fileName: string, tensorName: string, dimensions: number | number[]): File {
  const shape = typeof dimensions === 'number' ? [dimensions] : dimensions
  const dataLength = shape.reduce((size, dim) => size * dim, 4)
  const json = JSON.stringify({
    [tensorName]: { dtype: 'F32', shape, data_offsets: [0, dataLength] },
  })
  const header = new TextEncoder().encode(json.padEnd(Math.ceil(json.length / 8) * 8))
  const bytes = new Uint8Array(8 + header.length + dataLength)
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true)
  bytes.set(header, 8)
  return new File([bytes], fileName)
}

describe('local SafeTensors shard inventory', () => {
  afterEach(clearLocalCheckpoints)
  afterEach(clearApiCache)

  it('keeps the scene, inventory and export tied to the selected file when names repeat', async () => {
    const open = (size: number) => registerLocalCheckpointFiles([
      shard('model.safetensors', 'model.layers.0.self_attn.q_proj.weight', [size, size]),
    ])
    const first = await open(2)
    expect((await fetchCompiledScene(first)).archSpec.verified_params).toBe(4)
    expect((await fetchModelInventory(first)).tensors[0].shape).toEqual([2, 2])

    const second = await open(4)
    expect((await fetchCompiledScene(second)).archSpec.verified_params).toBe(16)
    expect((await fetchModelInventory(second)).tensors[0].shape).toEqual([4, 4])
    const exportedText = async (id: string) => {
      const svg = await generateDiagramSvg(id, 'preset3')
      return new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement.textContent?.replace(/\s+/g, ' ')
    }
    expect(await exportedText(second)).toContain('16 verified params')
    expect(await exportedText(first)).toContain('4 verified params')
  })

  it.each([
    ['a.safetensors', 2, 'b.safetensors', 3],
    ['b.safetensors', 3, 'a.safetensors', 2],
    ['a.safetensors', 2, 'b.safetensors', 2],
  ])('rejects duplicate tensor names from %s and a second shard', async (a, lengthA, b, lengthB) => {
    await expect(registerLocalCheckpointFiles([shard(a, 'x', lengthA), shard(b, 'x', lengthB)]))
      .rejects.toThrow(`Tensor 'x' appears in both '${a}' and '${b}'.`)
    expect(getLocalCheckpoint(`local/${a.replace(/\.safetensors$/, '')}`)).toBeNull()
  })

  it('keeps inventory and evidence consistent for disjoint shards', async () => {
    const id = await registerLocalCheckpointFiles([
      shard('left.safetensors', 'left.weight', 2),
      shard('right.safetensors', 'right.weight', 3),
    ])
    const evidence = await loadModelEvidence(id)
    expect(evidence.inventory.tensors.map(t => [t.name, t.shape])).toEqual([
      ['left.weight', [2]],
      ['right.weight', [3]],
    ])
    expect(evidence.weightMap).toEqual({ 'left.weight': 'left.safetensors', 'right.weight': 'right.safetensors' })
    expect(evidence.tensorMeta).toEqual({
      'left.weight': { shape: [2], dtype: 'F32' },
      'right.weight': { shape: [3], dtype: 'F32' },
    })
  })
})
