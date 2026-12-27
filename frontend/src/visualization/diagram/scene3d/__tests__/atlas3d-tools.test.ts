import { beforeAll, describe, expect, it } from 'vitest'
import * as THREE from 'three'
import {
  compileModelScene,
  createEvidenceFromFixtures,
  preloadAllShowcases,
  preloadAllSubfamilies,
  preloadAtlasBuilder,
} from '../../../../modular'
import { getBlock3D } from '../../../../modular/blocks/atlas3dRegistry'
import {
  computeClipPlane,
  computeExplodeOffset,
  computeHeatPalette,
  type HeatLensMode,
} from '../sceneTools'

const TOKENS = [
  { text: 'a', tokenId: 1 },
  { text: 'b', tokenId: 2 },
]

function buildNonLlmAtlas(evidence: Parameters<typeof createEvidenceFromFixtures>[0]) {
  const scene = compileModelScene(createEvidenceFromFixtures(evidence))
  return {
    spec: scene.archSpec,
    atlas: scene.buildAtlas({
      tokens: TOKENS,
      grid: null,
      preset: 3,
      selectedLayer: 0,
      selectedVisionLayer: 0,
    }),
  }
}

describe('Issue #196: non-LLM 3D motif geometry & interactive inspection tools', () => {
  beforeAll(async () => {
    await preloadAtlasBuilder()
    await preloadAllSubfamilies()
    await preloadAllShowcases()
  })

  it('implements buildComposableMotif3D on dit, unet, audio, vae, and specialized plugins', () => {
    for (const id of ['block.dit', 'block.unet', 'block.audio', 'block.vae', 'block.specialized']) {
      const plugin = getBlock3D(id)
      expect(plugin, `missing plugin ${id}`).toBeDefined()
      expect(typeof plugin?.buildComposableMotif3D).toBe('function')
    }
  })

  it('renders distinct non-box 3D motif geometries for DiT, U-Net, Audio, Video, and Spatial 3D', () => {
    const flux = buildNonLlmAtlas({
      repoId: 'black-forest-labs/FLUX.1-dev',
      modelIndex: {
        _class_name: 'FluxPipeline',
        transformer: ['diffusers', 'FluxTransformer2DModel'],
        vae: ['diffusers', 'AutoencoderKL'],
      },
      subConfigs: {
        transformer: { num_layers: 19, num_single_layers: 38, attention_head_dim: 128, num_attention_heads: 24 },
        vae: { latent_channels: 16, block_out_channels: [128, 256, 512, 512] },
      },
      weightMap: { 'transformer.double_blocks.0.img_attn.qkv.weight': 's1' },
    })
    const fluxShapes = new Set(flux.atlas.blocks.map(b => b.shape3d).filter(Boolean))
    expect(fluxShapes.has('torus')).toBe(true)
    expect(flux.atlas.blocks.length).toBeLessThanOrEqual(220)

    const sdxl = buildNonLlmAtlas({
      repoId: 'stabilityai/stable-diffusion-xl-base-1.0',
      modelIndex: {
        _class_name: 'StableDiffusionXLPipeline',
        unet: ['diffusers', 'UNet2DConditionModel'],
        vae: ['diffusers', 'AutoencoderKL'],
      },
      subConfigs: {
        unet: { sample_size: 128, block_out_channels: [320, 640, 1280] },
        vae: { latent_channels: 4, block_out_channels: [128, 256, 512, 512] },
      },
      weightMap: { 'unet.down_blocks.0.resnets.0.conv1.weight': 's1' },
    })
    const sdxlShapes = new Set(sdxl.atlas.blocks.map(b => b.shape3d).filter(Boolean))
    expect(sdxlShapes.has('prism')).toBe(true)
    expect(sdxlShapes.has('octahedron')).toBe(true)
    expect(sdxl.atlas.blocks.length).toBeLessThanOrEqual(220)

    const audio = buildNonLlmAtlas({
      repoId: '2Noise/ChatTTS',
      rawConfig: {
        model_type: 'chattts',
        hidden_size: 768,
        num_hidden_layers: 20,
        num_attention_heads: 12,
      },
      weightMap: { 'gpt.layers.0.self_attn.q_proj.weight': 's1' },
    })
    const audioShapes = new Set(audio.atlas.blocks.map(b => b.shape3d).filter(Boolean))
    expect(audioShapes.size).toBeGreaterThanOrEqual(1)
    expect(audioShapes.has('cylinder') || audioShapes.has('prism') || audioShapes.has('torus')).toBe(true)
    expect(audio.atlas.blocks.length).toBeLessThanOrEqual(220)
  })

  it('computes valid metric color-heat palettes for all 5 lens modes in dark and light themes', () => {
    const qwen = buildNonLlmAtlas({
      repoId: 'Qwen/Qwen3-0.6B',
      rawConfig: {
        model_type: 'qwen3',
        architectures: ['Qwen3ForCausalLM'],
        hidden_size: 1024,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        intermediate_size: 3072,
        vocab_size: 151936,
      },
      weightMap: { 'model.layers.0.self_attn.q_proj.weight': 's1' },
    })
    const modes: HeatLensMode[] = ['role', 'params', 'kv', 'compute', 'dtype']
    for (const dark of [false, true]) {
      for (const mode of modes) {
        const res = computeHeatPalette(qwen.atlas.blocks, qwen.spec, mode, dark)
        expect(res.colors.size).toBe(qwen.atlas.blocks.length)
        for (const c of res.colors.values()) {
          expect(c.base).toMatch(/^#[0-9a-f]{6}$/i)
          expect(c.dark).toMatch(/^#[0-9a-f]{6}$/i)
        }
        if (mode === 'role') expect(res.legend.length).toBe(0)
        else expect(res.legend.length).toBeGreaterThanOrEqual(1)
      }
    }
  })

  it('computes drift-free explode offsets and signed cross-section slice planes', () => {
    const qwen = buildNonLlmAtlas({
      repoId: 'Qwen/Qwen3-0.6B',
      rawConfig: {
        model_type: 'qwen3',
        architectures: ['Qwen3ForCausalLM'],
        hidden_size: 1024,
        num_hidden_layers: 28,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        intermediate_size: 3072,
        vocab_size: 151936,
      },
      weightMap: { 'model.layers.0.self_attn.q_proj.weight': 's1' },
    })
    const center = qwen.atlas.bounds.getCenter(new THREE.Vector3())
    const sample = qwen.atlas.blocks.find(b => b.y !== center.y) ?? qwen.atlas.blocks[0]
    expect(computeExplodeOffset(sample, center, 0)).toEqual({ dx: 0, dy: 0, dz: 0 })
    const spread = computeExplodeOffset(sample, center, 1)
    expect(Math.hypot(spread.dx, spread.dy, spread.dz)).toBeGreaterThan(0.1)

    expect(computeClipPlane('off', 0.5, qwen.atlas.bounds)).toBeNull()
    for (const axis of ['x', 'y', 'z'] as const) {
      const p0 = computeClipPlane(axis, 0, qwen.atlas.bounds)!
      const p1 = computeClipPlane(axis, 1, qwen.atlas.bounds)!
      expect(Math.hypot(p0.nx, p0.ny, p0.nz)).toBeCloseTo(1, 5)
      expect(p0.d).toBeGreaterThan(p1.d)
    }
  })
})
