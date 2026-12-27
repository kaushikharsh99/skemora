import { describe, expect, it } from 'vitest'
import {
  buildEmbedIframeSnippet,
  buildEmbedMarkdownSnippet,
  buildEmbedUrl,
  exportArchBundleJson,
  exportLayoutToDot,
  exportLayoutToMermaid,
  exportTensorBomCsv,
  exportTensorBomMarkdown,
  generatePyTorchSkeleton,
  isEmbedMode,
} from '../index'
import { parseConfig } from '../../spec'
import { buildSemanticTree } from '../../semantic/tree'
import { computeDiagramLayout } from '../../semantic/layout'
import type { TensorInfo } from '../../../graph/types'

const LLAMA_CFG = {
  model_type: 'llama',
  architectures: ['LlamaForCausalLM'],
  hidden_size: 256,
  intermediate_size: 512,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  vocab_size: 1024,
  tie_word_embeddings: true,
}

describe('exports, PyTorch skeleton codegen, and iframe embed mode (#197)', () => {
  it('exports syntactically valid Mermaid flowchart and Graphviz DOT graphs', () => {
    const spec = parseConfig(LLAMA_CFG, 'test/mini-llama')
    const tree = buildSemanticTree(spec, [], 0)
    const layout = computeDiagramLayout(tree, spec, {
      preset: 2,
      expandedIds: new Set(),
      collapsedIds: new Set(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      activeStage: 'all',
      selectedNodeId: null,
      focusedNodeId: null,
    })

    const mmd = exportLayoutToMermaid(layout, spec)
    expect(mmd.startsWith('flowchart TD\n')).toBe(true)
    expect(mmd).toContain('-->')

    const dot = exportLayoutToDot(layout, spec)
    expect(dot.startsWith('digraph SkemoraModel {')).toBe(true)
    expect(dot).toContain('->')
    expect(dot.trimEnd().endsWith('}')).toBe(true)
  })

  it('exports Tensor BOM CSV (neutralizing formulas), Markdown, and canonical JSON bundle', () => {
    const spec = parseConfig(LLAMA_CFG, 'test/mini-llama')
    const tensors: TensorInfo[] = [
      {
        name: '=SUM(A1)',
        shape: [1024, 256],
        dtype: 'BF16',
        numel: 262144,
        bytes: 524288,
        shard: 'model.safetensors',
        layer: null,
        module: 'embed_tokens',
        category: 'embedding',
        expert: null,
        is_verified_shape: true,
      },
    ]
    const csv = exportTensorBomCsv(tensors)
    expect(csv).toContain("'=SUM(A1)")
    expect(csv).toContain('[1024x256]')
    expect(csv).toContain('BF16')

    const md = exportTensorBomMarkdown(tensors)
    expect(md).toContain('| Tensor | Layer |')
    expect(md).toContain('model.safetensors')

    const bundle = JSON.parse(exportArchBundleJson('test/mini-llama', spec, tensors))
    expect(bundle.schema).toBe('skemora.bundle.v1')
    expect(bundle.tensorCount).toBe(1)
    expect(bundle.spec.hidden_size).toBe(256)
  })

  it('generates PyTorch nn.Module skeletons matching configured dimensions for dense, MoE, and MLA presets', () => {
    const densePy = generatePyTorchSkeleton(parseConfig(LLAMA_CFG, 'test/mini-llama'))
    expect(densePy).toContain('nn.Embedding(1024, 256)')
    expect(densePy).toContain('nn.Linear(256, 512, bias=False)')
    expect(densePy).toContain('with torch.device("meta"):')
    expect(densePy).toContain('tied embeddings')

    const moeSpec = parseConfig(
      { ...LLAMA_CFG, model_type: 'qwen3_moe', num_experts: 8, num_experts_per_tok: 2, moe_intermediate_size: 128 },
      'test/mini-moe'
    )
    const moePy = generatePyTorchSkeleton(moeSpec)
    expect(moePy).toContain('Sparse MoE (8 routed experts, top-2)')
    expect(moePy).toContain('nn.Linear(256, 128, bias=False)')

    const mlaSpec = parseConfig(
      { ...LLAMA_CFG, model_type: 'deepseek_v3', kv_lora_rank: 64, qk_nope_head_dim: 32, qk_rope_head_dim: 32, v_head_dim: 32 },
      'test/mini-mla'
    )
    const mlaPy = generatePyTorchSkeleton(mlaSpec)
    expect(mlaPy).toContain('Multi-Head Latent Attention (MLA)')
  })

  it('detects ?embed=1 mode and generates safe iframe and Markdown snippets', () => {
    expect(isEmbedMode('?model=Qwen/Qwen3-0.6B&embed=1')).toBe(true)
    expect(isEmbedMode('?model=Qwen/Qwen3-0.6B&embed=true')).toBe(true)
    expect(isEmbedMode('?model=Qwen/Qwen3-0.6B')).toBe(false)

    const url = buildEmbedUrl('https://skemora.vercel.app/', 'Qwen/Qwen3-0.6B', { view: '3d', preset: 2 })
    expect(url).toContain('embed=1')
    expect(url).toContain('view=3d')
    expect(url).toContain('preset=2')

    const iframe = buildEmbedIframeSnippet('https://skemora.vercel.app', 'Qwen/Qwen3-0.6B')
    expect(iframe).toContain('<iframe src=')
    expect(iframe).toContain('loading="lazy"')

    const md = buildEmbedMarkdownSnippet('https://skemora.vercel.app', 'Qwen/Qwen3-0.6B')
    expect(md).toContain('[![Explore Qwen/Qwen3-0.6B on Skemora]')
  })
})
