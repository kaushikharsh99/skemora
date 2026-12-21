import type { SemanticNode } from '../../../engine/semantic/types'
import type { Block2DContext } from '../types'
import type { MlpDetectedSpec } from './detect'

function formatActLabel(raw: string): string {
  const a = raw.toLowerCase()
  if (a === 'silu' || a === 'swish' || a === 'swiglu') return 'SiLU'
  if (a === 'gelu_pytorch_tanh' || a === 'gelu_new' || a === 'gelu_fast' || a === 'gelu_tanh' || a === 'geglu') {
    return 'GELU (tanh)'
  }
  if (a === 'quick_gelu') return 'QuickGELU'
  if (a.startsWith('gelu')) return 'GELU'
  if (a === 'relu2' || a === 'squared_relu') return 'ReLU²'
  if (a === 'relu') return 'ReLU'
  if (a === 'tanh') return 'Tanh'
  return raw.toUpperCase()
}

/**
 * Builds 2D SemanticNode subtrees for Dense FFN variants:
 * 2-layer MLP (`fc1 -> act -> fc2`), Fused Gate+Up, or 3-matrix SwiGLU/GeGLU.
 */
export function buildMlp2D(detected: MlpDetectedSpec, ctx: Block2DContext): SemanticNode {
  const { spec, layerIdx: L, component: comp, idPrefix, hiddenSize: h, helpers } = ctx
  const { tref, findAny, resolveParamInfo, linearShapeStr } = helpers
  const intermediate = ctx.intermediateSize ?? detected.intermediateSize
  const isGpt2 = spec.model_type.toLowerCase() === 'gpt2'
  const isBloom = spec.model_type.toLowerCase() === 'bloom'

  const mlpGenericTs = findAny('mlp', comp)
  const gateTs = findAny('gate_proj', comp)
  const upTs = findAny('up_proj', comp)
  const downTs = findAny('down_proj', comp)
  if (gateTs.length === 0) gateTs.push(...mlpGenericTs.filter(t => t.name.includes('.wi_0.')))
  if (upTs.length === 0) upTs.push(...mlpGenericTs.filter(t => t.name.includes('.wi_1.')))
  if (downTs.length === 0 && gateTs.length > 0) downTs.push(...mlpGenericTs.filter(t => t.name.includes('.wo.')))
  const fusedGateUpTs = findAny('mlp_gate_up_fused', comp)
  const fc1Ts = findAny('fc1', comp)
  const fc2Ts = findAny('fc2', comp)
  if (fc1Ts.length === 0) fc1Ts.push(...mlpGenericTs.filter(t => t.name.includes('.wi.')))
  if (fc2Ts.length === 0 && gateTs.length === 0) fc2Ts.push(...mlpGenericTs.filter(t => t.name.includes('.wo.')))

  const isGated = detected.isGated
  const actLabel = ctx.activationLabel ?? formatActLabel(detected.activation)

  if (!isGated || (fc1Ts.length > 0 && gateTs.length === 0 && fusedGateUpTs.length === 0)) {
    const mlpTs = [...fc1Ts, ...fc2Ts]
    const bias1 = detected.mlpBias ? intermediate : 0
    const bias2 = detected.mlpBias ? h : 0
    const ffnChildren: SemanticNode[] = [
      {
        id: `${idPrefix}_fc1`,
        kind: 'fc1',
        label: isGpt2 ? 'MLP Up Projection (c_fc)' : isBloom ? 'MLP FC1 (dense_h_to_4h)' : 'MLP FC1 Projection',
        sublabel: `${h} → ${intermediate}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: fc1Ts.map(tref),
        ...resolveParamInfo(fc1Ts, h * intermediate + bias1),
        in_dim: h,
        out_dim: intermediate,
        shape_str: linearShapeStr(fc1Ts, h, intermediate, isGpt2),
        dtype: fc1Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Expands hidden states to intermediate MLP width.',
        evidence:
          fc1Ts[0]?.name ||
          (isGpt2
            ? `transformer.h.${L}.mlp.c_fc.weight`
            : isBloom
              ? `h.${L}.mlp.dense_h_to_4h.weight`
              : `model.layers.${L}.mlp.fc1.weight`),
      },
      {
        id: `${idPrefix}_act`,
        kind: 'act_op',
        label: `${actLabel} Activation`,
        sublabel: `Elementwise ${actLabel} [B, S, ${intermediate}]`,
        badge: 'ACTIVATION',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${intermediate}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: `Applies ${actLabel} non-linearity without gating.`,
      },
      {
        id: `${idPrefix}_fc2`,
        kind: 'fc2',
        label: isGpt2 ? 'MLP Down Projection (c_proj)' : isBloom ? 'MLP FC2 (dense_4h_to_h)' : 'MLP FC2 Projection',
        sublabel: `${intermediate} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: fc2Ts.map(tref),
        ...resolveParamInfo(fc2Ts, intermediate * h + bias2),
        in_dim: intermediate,
        out_dim: h,
        shape_str: linearShapeStr(fc2Ts, intermediate, h, isGpt2),
        dtype: fc2Ts[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects intermediate MLP activations back to hidden dimension.',
        evidence:
          fc2Ts[0]?.name ||
          (isGpt2
            ? `transformer.h.${L}.mlp.c_proj.weight`
            : isBloom
              ? `h.${L}.mlp.dense_4h_to_h.weight`
              : `model.layers.${L}.mlp.fc2.weight`),
      },
    ]

    return {
      id: `${idPrefix}_ffn`,
      kind: 'ffn',
      label: 'Feed forward',
      sublabel: `2-Layer MLP (${actLabel}): ${h} → ${intermediate} → ${h}`,
      badge: 'MLP',
      layerIndex: L,
      component: comp,
      tensors: mlpTs.map(tref),
      ...resolveParamInfo(mlpTs, 2 * h * intermediate + bias1 + bias2),
      is_expandable: true,
      default_detail_level: 1,
      children: ffnChildren,
      description: `Standard 2-layer feed-forward network (fc1 → ${actLabel} → fc2).`,
      evidence: fc1Ts[0]?.name || `model.layers.${L}.mlp`,
    }
  }

  if (fusedGateUpTs.length > 0 && gateTs.length === 0) {
    const mlpTs = [...fusedGateUpTs, ...downTs]
    const fusedGateBias = detected.mlpBias ? 2 * intermediate : 0
    const fusedDownBias = detected.mlpBias ? h : 0
    const gatedName =
      actLabel === 'SiLU'
        ? 'SwiGLU'
        : actLabel.startsWith('GELU')
          ? 'GeGLU'
          : actLabel === 'ReLU²'
            ? 'ReLU²GLU'
            : `${actLabel} GLU`
    const ffnChildren: SemanticNode[] = [
      {
        id: `${idPrefix}_gate_up_fused`,
        kind: 'gate_up_fused',
        label: 'Fused Gate+Up (gate_up_proj)',
        sublabel: `${h} → 2 × ${intermediate}`,
        badge: 'FUSED MLP',
        layerIndex: L,
        component: 'text',
        tensors: fusedGateUpTs.map(tref),
        ...resolveParamInfo(fusedGateUpTs, 2 * h * intermediate + fusedGateBias),
        in_dim: h,
        out_dim: 2 * intermediate,
        shape_str: linearShapeStr(fusedGateUpTs, h, 2 * intermediate, false),
        dtype: fusedGateUpTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Fused linear projection outputting both gate and up chunks.',
        evidence: fusedGateUpTs[0]?.name || `model.layers.${L}.mlp.gate_up_proj.weight`,
      },
      {
        id: `${idPrefix}_hadamard`,
        kind: 'hadamard_op',
        label: `Split + ${actLabel}(Gate) ⊗ Up`,
        sublabel: `[B, S, ${intermediate}]`,
        badge: 'GATED ACT',
        layerIndex: L,
        component: 'text',
        shape_str: `[B, seq, ${intermediate}]`,
        is_expandable: false,
        default_detail_level: 3,
        description: 'Splits fused output into gate and up halves and computes gated elementwise product.',
      },
      {
        id: `${idPrefix}_down_proj`,
        kind: 'down_proj',
        label: 'Down Projection (down_proj)',
        sublabel: `${intermediate} → ${h}`,
        badge: 'LINEAR',
        layerIndex: L,
        component: 'text',
        tensors: downTs.map(tref),
        ...resolveParamInfo(downTs, intermediate * h + fusedDownBias),
        in_dim: intermediate,
        out_dim: h,
        shape_str: linearShapeStr(downTs, intermediate, h, false),
        dtype: downTs[0]?.dtype || null,
        is_expandable: false,
        default_detail_level: 2,
        description: 'Projects gated activations back down to residual stream dimension.',
        evidence: downTs[0]?.name || `model.layers.${L}.mlp.down_proj.weight`,
      },
    ]

    return {
      id: `${idPrefix}_ffn`,
      kind: 'ffn',
      label: 'Feed forward',
      sublabel: `Fused ${gatedName}: ${h} → ${intermediate} → ${h}`,
      badge: 'FFN',
      layerIndex: L,
      component: 'text',
      tensors: mlpTs.map(tref),
      ...resolveParamInfo(mlpTs, 3 * h * intermediate + fusedGateBias + fusedDownBias),
      is_expandable: true,
      default_detail_level: 1,
      children: ffnChildren,
      description: `Fused gated feed-forward network (gate_up_proj → ${gatedName} → down_proj).`,
      evidence: fusedGateUpTs[0]?.name || `model.layers.${L}.mlp`,
    }
  }

  const mlpTs = [...gateTs, ...upTs, ...downTs]
  const gateBias = detected.mlpBias ? intermediate : 0
  const downBias = detected.mlpBias ? h : 0
  const ffnChildren: SemanticNode[] = [
    {
      id: `${idPrefix}_gate_proj`,
      kind: 'gate_proj',
      label: 'Gate Projection (gate_proj)',
      sublabel: `${h} → ${intermediate}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: gateTs.map(tref),
      ...resolveParamInfo(gateTs, h * intermediate + gateBias),
      in_dim: h,
      out_dim: intermediate,
      shape_str: linearShapeStr(gateTs, h, intermediate, false),
      dtype: gateTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects hidden dimension to intermediate size for gating.',
      evidence: gateTs[0]?.name || `model.layers.${L}.mlp.gate_proj.weight`,
    },
    {
      id: `${idPrefix}_act`,
      kind: 'act_op',
      label: `${actLabel} Non-Linearity`,
      badge: 'ACTIVATION',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${intermediate}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: `Applies ${actLabel} non-linearity to gate_proj output.`,
    },
    {
      id: `${idPrefix}_up_proj`,
      kind: 'up_proj',
      label: 'Up Projection (up_proj)',
      sublabel: `${h} → ${intermediate}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: upTs.map(tref),
      ...resolveParamInfo(upTs, h * intermediate + gateBias),
      in_dim: h,
      out_dim: intermediate,
      shape_str: linearShapeStr(upTs, h, intermediate, false),
      dtype: upTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects hidden dimension into the expanded feed-forward channel.',
      evidence: upTs[0]?.name || `model.layers.${L}.mlp.up_proj.weight`,
    },
    {
      id: `${idPrefix}_hadamard`,
      kind: 'hadamard_op',
      label: 'Elementwise Product (Gate ⊗ Up)',
      badge: 'MULTIPLY',
      layerIndex: L,
      component: 'text',
      shape_str: `[B, seq, ${intermediate}]`,
      is_expandable: false,
      default_detail_level: 3,
      description: 'Multiplies activated gate output with up_proj output point-by-point.',
    },
    {
      id: `${idPrefix}_down_proj`,
      kind: 'down_proj',
      label: 'Down Projection (down_proj)',
      sublabel: `${intermediate} → ${h}`,
      badge: 'LINEAR',
      layerIndex: L,
      component: 'text',
      tensors: downTs.map(tref),
      ...resolveParamInfo(downTs, intermediate * h + downBias),
      in_dim: intermediate,
      out_dim: h,
      shape_str: linearShapeStr(downTs, intermediate, h, false),
      dtype: downTs[0]?.dtype || null,
      is_expandable: true,
      default_detail_level: 2,
      description: 'Projects intermediate representation back to residual stream dimension.',
      evidence: downTs[0]?.name || `model.layers.${L}.mlp.down_proj.weight`,
    },
  ]

  return {
    id: `${idPrefix}_ffn`,
    kind: 'ffn',
    label: 'Feed forward',
    sublabel: `Gated (${actLabel}): ${h} → ${intermediate} → ${h}`,
    badge: 'FFN',
    layerIndex: L,
    component: comp,
    tensors: mlpTs.map(tref),
    ...resolveParamInfo(mlpTs, 3 * h * intermediate + 2 * gateBias + downBias),
    is_expandable: true,
    default_detail_level: 1,
    children: ffnChildren,
    description: `Gated feed-forward network (${actLabel}(gate) ⊗ up → down).`,
    evidence: gateTs[0]?.name || `model.layers.${L}.mlp`,
  }
}
