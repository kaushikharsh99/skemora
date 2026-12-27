import { describe, it, expect } from 'vitest'
import { createRoot } from 'react-dom/client'
import { act } from 'react'
import type { DiagramLayout, LayoutedNode } from '../../../../engine/semantic/types'
import { computeCulledNodeIds, computeVisibleWorldRect } from '../culling'
import { filterLayoutNodes, parseNodeFilterQuery } from '../nodeFilter'
import { pushHistorySnapshot, type DiagramHistorySnapshot } from '../../hooks/useDiagramHistory'
import { computeStructuralDiff } from '../../../../engine/diff/structuralDiff'
import { Diagram2DViewport } from '../Diagram2DViewport'
import { parseConfig } from '../../../../engine/spec'
import { buildSemanticTree } from '../../../../engine/semantic/tree'
import { computeDiagramLayout } from '../../../../engine/semantic/layout'

function makeNode(id: string, x: number, y: number, w = 200, h = 60, extra: Partial<LayoutedNode> = {}): LayoutedNode {
  return {
    id,
    kind: 'attention',
    label: id,
    is_expandable: false,
    default_detail_level: 1,
    x,
    y,
    width: w,
    height: h,
    isExpanded: false,
    cx: x + w / 2,
    topY: y,
    bottomY: y + h,
    leftX: x,
    rightX: x + w,
    ...extra,
  }
}

describe('2D Canvas virtualization & viewport culling (Issue #198)', () => {
  it('culls offscreen nodes on a synthetic 128-layer / 256-expert graph in < 25ms and preserves pinned nodes', () => {
    const allNodes = new Map<string, LayoutedNode>()
    for (let l = 0; l < 128; l++) {
      allNodes.set(`layer_${l}_attn`, makeNode(`layer_${l}_attn`, 0, l * 140, 240, 60, { layerIndex: l, kind: 'attention' }))
      allNodes.set(`layer_${l}_moe`, makeNode(`layer_${l}_moe`, 0, l * 140 + 70, 240, 56, { layerIndex: l, kind: 'moe' }))
    }
    for (let e = 0; e < 256; e++) {
      allNodes.set(`layer_0_expert_${e}`, makeNode(`layer_0_expert_${e}`, 320 + e * 120, 0, 100, 44, { layerIndex: 0, expertIndex: e, kind: 'moe_expert' }))
    }
    expect(allNodes.size).toBe(512)

    const worldRect = computeVisibleWorldRect(1200, 800, 0, 0, 1.0, 100)
    const pinned = new Set(['layer_127_moe', 'layer_0_expert_250'])

    const t0 = performance.now()
    const culled = computeCulledNodeIds(allNodes, worldRect, pinned)
    const elapsedMs = performance.now() - t0

    expect(elapsedMs).toBeLessThan(25)
    expect(culled.has('layer_0_attn')).toBe(false)
    expect(culled.has('layer_120_attn')).toBe(true)
    expect(culled.has('layer_0_expert_150')).toBe(true)
    // Pinned selected/focused nodes must remain visible even offscreen
    expect(culled.has('layer_127_moe')).toBe(false)
    expect(culled.has('layer_0_expert_250')).toBe(false)
  })

  it('never culls small diagrams below the threshold', () => {
    const allNodes = new Map<string, LayoutedNode>()
    allNodes.set('a', makeNode('a', 50000, 50000))
    const culled = computeCulledNodeIds(allNodes, computeVisibleWorldRect(800, 600, 0, 0, 1))
    expect(culled.size).toBe(0)
  })
})

describe('2D Canvas predicate node filter (Issue #198)', () => {
  it('supports dtype, params threshold, layer, expert, module, and combined AND predicates', () => {
    const nodes = new Map<string, LayoutedNode>([
      ['layer_0_q_proj', makeNode('layer_0_q_proj', 0, 0, 100, 40, { kind: 'q_proj', layerIndex: 0, dtype: 'BF16', params: 16_777_216 })],
      ['layer_0_norm_1', makeNode('layer_0_norm_1', 0, 60, 100, 40, { kind: 'norm_1', layerIndex: 0, dtype: 'F32', params: 4_096 })],
      ['layer_5_moe', makeNode('layer_5_moe', 0, 120, 100, 40, { kind: 'moe', layerIndex: 5, dtype: 'BF16', params: 2_000_000_000 })],
      ['layer_5_expert_3', makeNode('layer_5_expert_3', 0, 180, 100, 40, { kind: 'moe_expert', layerIndex: 5, expertIndex: 3, dtype: 'FP8', params: 50_000_000 })],
    ])

    expect(parseNodeFilterQuery('dtype:BF16 params>10M').length).toBe(2)
    expect(Array.from(filterLayoutNodes(nodes, 'dtype:BF16')!.matched).sort()).toEqual(['layer_0_q_proj', 'layer_5_moe'])
    expect(Array.from(filterLayoutNodes(nodes, 'params>=1B')!.matched)).toEqual(['layer_5_moe'])
    expect(Array.from(filterLayoutNodes(nodes, 'params<1M')!.matched)).toEqual(['layer_0_norm_1'])
    expect(Array.from(filterLayoutNodes(nodes, 'layer:0 dtype:BF16')!.matched)).toEqual(['layer_0_q_proj'])
    expect(Array.from(filterLayoutNodes(nodes, 'module:moe expert:3')!.matched)).toEqual(['layer_5_expert_3'])
    expect(filterLayoutNodes(nodes, '   ')).toBeNull()
  })
})

describe('2D Canvas undo/redo history stack (Issue #198)', () => {
  const base: DiagramHistorySnapshot = {
    preset: 1,
    expandedIds: [],
    collapsedIds: [],
    selectedLayer: 0,
    selectedVisionLayer: 0,
    activeStage: 'all',
    selectedNodeId: null,
    focusedNodeId: null,
  }

  it('deduplicates identical snapshots, truncates redo branch on new push, and caps length', () => {
    let stack = { entries: [base], index: 0 }
    stack = pushHistorySnapshot(stack, { ...base })
    expect(stack.entries.length).toBe(1)

    stack = pushHistorySnapshot(stack, { ...base, preset: 2 })
    stack = pushHistorySnapshot(stack, { ...base, preset: 3 })
    expect(stack.entries.length).toBe(3)
    expect(stack.index).toBe(2)

    // Simulate undo then push new branch
    stack = { ...stack, index: 1 }
    stack = pushHistorySnapshot(stack, { ...base, preset: 2, selectedNodeId: 'embed_tokens' })
    expect(stack.entries.length).toBe(3)
    expect(stack.entries[2].selectedNodeId).toBe('embed_tokens')

    for (let i = 0; i < 60; i++) {
      stack = pushHistorySnapshot(stack, { ...base, selectedLayer: i })
    }
    expect(stack.entries.length).toBe(50)
  })
})

describe('2D Canvas incremental DOM selection updates (Issue #198)', () => {
  it('toggles node-selected and aria-pressed without replacing the SVG DOM element', async () => {
    ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    const svg = `<svg viewBox="0 0 400 200"><g data-node-id="a" aria-pressed="false" class="interactive-node"><rect width="100" height="40"/></g><g data-node-id="b" aria-pressed="false" class="interactive-node"><rect x="120" width="100" height="40"/></g></svg>`
    const layout: DiagramLayout = {
      width: 400,
      height: 200,
      viewBox: '0 0 400 200',
      rootNodes: [],
      allNodes: new Map([
        ['a', makeNode('a', 0, 0, 100, 40)],
        ['b', makeNode('b', 120, 0, 100, 40)],
      ]),
      residualRails: [],
      callouts: [],
    }
    const stageRef = { current: document.createElement('div') }
    Object.defineProperty(stageRef.current, 'clientWidth', { value: 800 })
    Object.defineProperty(stageRef.current, 'clientHeight', { value: 600 })
    const host = document.createElement('div')
    document.body.appendChild(host)
    const root = createRoot(host)

    await act(async () => {
      root.render(
        <Diagram2DViewport
          svgString={svg}
          layout={layout}
          tx={0}
          ty={0}
          scale={1}
          stageRef={stageRef}
          selectedNodeId="a"
          focusedNodeId={null}
          matchedNodeIds={null}
        />
      )
    })
    const svgElBefore = host.querySelector('svg')
    expect(host.querySelector('[data-node-id="a"]')?.classList.contains('node-selected')).toBe(true)
    expect(host.querySelector('[data-node-id="a"]')?.getAttribute('aria-pressed')).toBe('true')

    await act(async () => {
      root.render(
        <Diagram2DViewport
          svgString={svg}
          layout={layout}
          tx={0}
          ty={0}
          scale={1}
          stageRef={stageRef}
          selectedNodeId="b"
          focusedNodeId={null}
          matchedNodeIds={new Set(['b'])}
        />
      )
    })
    const svgElAfter = host.querySelector('svg')
    expect(svgElAfter).toBe(svgElBefore)
    expect(host.querySelector('[data-node-id="a"]')?.classList.contains('node-selected')).toBe(false)
    expect(host.querySelector('[data-node-id="a"]')?.getAttribute('data-filtered-out')).toBe('true')
    expect(host.querySelector('[data-node-id="b"]')?.classList.contains('node-selected')).toBe(true)
    expect(host.querySelector('[data-node-id="b"]')?.getAttribute('data-filtered-out')).toBeNull()

    await act(async () => {
      root.unmount()
    })
    host.remove()
  })
})

describe('Side-by-side 2D structural diff (Issue #198)', () => {
  it('flags added MoE/blocks, resized dimensions, and attention ratio deltas', () => {
    const specA = parseConfig({
      model_type: 'qwen3',
      architectures: ['Qwen3ForCausalLM'],
      hidden_size: 1024,
      intermediate_size: 3072,
      num_hidden_layers: 28,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      vocab_size: 151936,
    }, 'model/a')
    const specB = parseConfig({
      model_type: 'llama',
      architectures: ['LlamaForCausalLM'],
      hidden_size: 2048,
      intermediate_size: 8192,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 32,
      vocab_size: 128256,
    }, 'model/b')
    const ws = {
      preset: 2 as const,
      expandedIds: new Set<string>(),
      collapsedIds: new Set<string>(),
      selectedLayer: 0,
      selectedVisionLayer: 0,
      activeStage: 'all' as const,
      selectedNodeId: null,
      focusedNodeId: null,
    }
    const layoutA = computeDiagramLayout(buildSemanticTree(specA, [], 0, 0), specA, ws)
    const layoutB = computeDiagramLayout(buildSemanticTree(specB, [], 0, 0), specB, ws)
    const diff = computeStructuralDiff(specA, specB, layoutA, layoutB)

    expect(diff.counts.resized + diff.counts.changed + diff.counts.added + diff.counts.removed).toBeGreaterThan(0)
    expect(diff.ratioDeltas.some(r => r.label === 'Layers' && r.value.includes('28 → 32'))).toBe(true)
    expect(diff.ratioDeltas.some(r => r.label === 'Hidden' && r.value.includes('1,024 → 2,048'))).toBe(true)
    expect(diff.ratioDeltas.some(r => r.label === 'Attention' && r.value.includes('GQA → MHA'))).toBe(true)
  })
})
