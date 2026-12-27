/**
 * Config-driven repeat count resolution, safe `dimExpr` / `shapeExpr` interpolation,
 * and domain-aware parameter estimators for non-native subfamilies (`Issue #193`).
 *
 * Strictly zero `eval` / `new Function` — supports simple arithmetic over numeric tokens.
 */
import type { DomainFamilyId, SubfamilyCatalogEntry, SubfamilyEngineIR } from './types'

function lookupNested(cfg: Record<string, any>, key: string): unknown {
  if (!key) return undefined
  if (Object.prototype.hasOwnProperty.call(cfg, key)) return cfg[key]
  const parts = key.split('.')
  let cur: any = cfg
  for (const part of parts) {
    if (cur == null || typeof cur !== 'object') return undefined
    cur = cur[part]
  }
  return cur
}

/**
 * Resolves `repeatCountKey` supporting both scalar numbers and numeric arrays
 * (e.g. Swin `depths: [2, 2, 6, 2]` -> `12`, Diffusers `layers_per_block: [2, 2, 2]`).
 */
export function resolveRepeatCount(
  cfg: Record<string, any>,
  key: string | undefined,
  fallback = 1,
): number {
  if (!key) return Math.max(1, fallback)
  const raw = lookupNested(cfg, key)
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) {
    return Math.round(raw)
  }
  if (Array.isArray(raw) && raw.length > 0) {
    const nums = raw.map(v => Number(v)).filter(v => Number.isFinite(v) && v > 0)
    if (nums.length > 0) {
      // Array keys like `depths` express per-stage counts; sum represents total depth.
      return Math.round(nums.reduce((a, b) => a + b, 0))
    }
  }
  return Math.max(1, fallback)
}

function firstPositiveNumber(cfg: Record<string, any>, keys: string[], fallback: number): number {
  for (const k of keys) {
    const v = lookupNested(cfg, k)
    if (typeof v === 'number' && Number.isFinite(v) && v > 0) return v
    if (Array.isArray(v) && v.length > 0) {
      const n = Number(v[0])
      if (Number.isFinite(n) && n > 0) return n
    }
  }
  return fallback
}

export function extractDimVars(cfg: Record<string, any>): Record<string, number> {
  const hidden = firstPositiveNumber(
    cfg,
    [
      'hidden_size', 'd_model', 'n_embd', 'embed_dim', 'dim', 'embedding_dim',
      'model_dim', 'cross_attention_dim', 'joint_attention_dim',
      'vision_config.hidden_size', 'text_config.hidden_size',
    ],
    768,
  )
  const layers = firstPositiveNumber(
    cfg,
    [
      'num_hidden_layers', 'num_layers', 'n_layer', 'encoder_layers', 'depth',
      'n_layers', 'num_blocks', 'n_estimators',
      'vision_config.num_hidden_layers', 'text_config.num_hidden_layers',
    ],
    12,
  )
  const depthsArr = lookupNested(cfg, 'depths')
  const effectiveLayers =
    Array.isArray(depthsArr) && depthsArr.every(v => typeof v === 'number' && v > 0)
      ? depthsArr.reduce((a: number, b: number) => a + b, 0)
      : layers
  const heads = firstPositiveNumber(
    cfg,
    ['num_attention_heads', 'encoder_attention_heads', 'num_heads', 'n_head', 'vision_config.num_attention_heads'],
    Math.max(1, Math.round(hidden / 64)),
  )
  const ffn = firstPositiveNumber(
    cfg,
    ['intermediate_size', 'encoder_ffn_dim', 'd_ff', 'ffn_dim'],
    hidden * 4,
  )
  const headDim = firstPositiveNumber(cfg, ['head_dim', 'attention_head_dim'], Math.max(1, Math.round(hidden / heads)))
  const vocab = firstPositiveNumber(cfg, ['vocab_size'], 0)
  const patch = firstPositiveNumber(cfg, ['patch_size', 'vision_config.patch_size'], 16)
  const latentC = firstPositiveNumber(cfg, ['latent_channels', 'in_channels'], 4)
  const experts = firstPositiveNumber(cfg, ['num_experts', 'n_routed_experts', 'num_local_experts'], 1)
  const topK = firstPositiveNumber(cfg, ['num_experts_per_tok', 'top_k'], 1)
  const blockOut = lookupNested(cfg, 'block_out_channels')
  const baseC =
    Array.isArray(blockOut) && typeof blockOut[0] === 'number' && blockOut[0] > 0
      ? blockOut[0]
      : firstPositiveNumber(cfg, ['base_channels', 'num_channels'], 64)
  const maxC =
    Array.isArray(blockOut) && blockOut.length > 0 && typeof blockOut[blockOut.length - 1] === 'number'
      ? blockOut[blockOut.length - 1]
      : baseC * 4

  return {
    D_enc: hidden,
    D_model: hidden,
    L_layers: effectiveLayers,
    H_heads: heads,
    D_ffn: ffn,
    D_head: headDim,
    V_vocab: vocab,
    P_patch: patch,
    C_latent: latentC,
    C_base: baseC,
    C_max: maxC,
    N_experts: experts,
    K_active: topK,
  }
}

function evalSimpleArith(expr: string): number | null {
  if (!/^[0-9+\-*/().\s]+$/.test(expr)) return null
  const tokens = expr.match(/[0-9]+(?:\.[0-9]+)?|[+\-*/()]/g)
  if (!tokens || tokens.length === 0) return null
  let pos = 0

  function parseExpr(): number {
    let val = parseTerm()
    while (pos < tokens!.length && (tokens![pos] === '+' || tokens![pos] === '-')) {
      const op = tokens![pos++]
      const rhs = parseTerm()
      val = op === '+' ? val + rhs : val - rhs
    }
    return val
  }
  function parseTerm(): number {
    let val = parseFactor()
    while (pos < tokens!.length && (tokens![pos] === '*' || tokens![pos] === '/')) {
      const op = tokens![pos++]
      const rhs = parseFactor()
      if (op === '/') val = rhs === 0 ? 0 : val / rhs
      else val = val * rhs
    }
    return val
  }
  function parseFactor(): number {
    if (tokens![pos] === '(') {
      pos++
      const val = parseExpr()
      if (tokens![pos] === ')') pos++
      return val
    }
    const n = Number(tokens![pos++])
    return Number.isFinite(n) ? n : NaN
  }

  const res = parseExpr()
  if (!Number.isFinite(res) || pos !== tokens.length) return null
  return Math.round(res)
}

/**
 * Interpolates symbolic dimension tokens (`D_enc`, `L_layers`, `H_heads`, `D_ffn`, `D_head`,
 * `P_patch`, `C_latent`, `C_base`, `C_max`, etc.) and evaluates simple `{expr}` arithmetic blocks.
 */
export function evaluateShapeExpr(tmpl: string, cfg: Record<string, any>): string {
  const vars = extractDimVars(cfg)
  let out = tmpl
  for (const [k, v] of Object.entries(vars)) {
    if (v <= 0 && k === 'V_vocab') continue
    out = out.replace(new RegExp(`\\b${k}\\b`, 'g'), String(Math.round(v)))
  }
  out = out.replace(/\{([0-9+\-*/().\s]+)\}/g, (_m, inner: string) => {
    const val = evalSimpleArith(inner)
    return val != null ? String(val) : inner
  })
  return out
}

export interface DomainParamEstimate {
  total: number
  active: number
  embed: number
  formulaLabel: string
}

/**
 * Per-domain parameter count estimator replacing the Transformer-only formula for non-LLM models.
 */
export function estimateDomainParams(
  entry: SubfamilyCatalogEntry,
  cfg: Record<string, any>,
  ir: SubfamilyEngineIR,
): DomainParamEstimate {
  const v = extractDimVars(cfg)
  const fam: DomainFamilyId = entry.domainFamily
  const id = entry.id.toLowerCase()
  const H = v.D_enc
  const L = Math.max(1, v.L_layers)
  const I = v.D_ffn
  const V = v.V_vocab
  const embed = V > 0 ? V * H : 0
  const maxRepeat = ir.nodes.reduce((m, n) => Math.max(m, n.repeatCount), 1)
  const blockLayers = Math.max(1, cfg.num_hidden_layers ?? cfg.num_layers ?? cfg.depth ?? maxRepeat)

  // Classical ML / tree ensembles: node counts & estimator leaves, never H^2 Transformer matrices.
  if (fam === 'classical_ml') {
    const nEst = firstPositiveNumber(cfg, ['n_estimators'], 100)
    const maxDepth = firstPositiveNumber(cfg, ['max_depth'], 6)
    const nodesPerTree = Math.min(4096, Math.pow(2, Math.min(12, maxDepth)) - 1)
    const total = Math.max(1, Math.round(nEst * nodesPerTree * 2))
    return { total, active: total, embed: 0, formulaLabel: 'tree_ensemble(n_estimators * nodes)' }
  }

  // Tabular neural/FT/GBDT models: feature columns + compact MLP/attention heads.
  if (fam === 'tabular') {
    if (/tree|forest|boost|gbdt/.test(id)) {
      const nEst = firstPositiveNumber(cfg, ['n_estimators'], 100)
      const total = Math.max(1, nEst * 128)
      return { total, active: total, embed: 0, formulaLabel: 'tabular_tree(n_estimators * 128)' }
    }
    const cols = firstPositiveNumber(cfg, ['num_features', 'n_features'], 64)
    const dTab = firstPositiveNumber(cfg, ['d_token', 'hidden_size', 'dim'], 192)
    const total = Math.max(1, Math.round(cols * dTab * 2 + blockLayers * (4 * dTab * dTab + dTab * dTab * 2)))
    return { total, active: total, embed: cols * dTab, formulaLabel: 'tabular_net(cols * d + L * block)' }
  }

  // U-Net / Conv pyramid architectures (SDXL, SD 1.5, ConvNeXt, Medical U-Net): channel-squared 3x3 kernels + spatial cross-attn.
  if (/unet|convnext|resnet|pyramid|conv/.test(id)) {
    const blockOut = cfg.block_out_channels
    if (Array.isArray(blockOut) && blockOut.length > 0) {
      const layersPer = firstPositiveNumber(cfg, ['layers_per_block'], 2)
      const downTypes = Array.isArray(cfg.down_block_types) ? (cfg.down_block_types as string[]) : null
      const tfPerBlock = cfg.transformer_layers_per_block
      const crossDim = firstPositiveNumber(cfg, ['cross_attention_dim'], 0)
      let sum = 0
      let hasSpatialAttn = false

      for (let i = 0; i < blockOut.length; i++) {
        const c = Number(blockOut[i]) || 320
        // Down stage has `layersPer` ResNets; Up stage has `layersPer + 1` ResNets + skip concats.
        const stageBlocks = downTypes ? 2 * layersPer + 1 : 2 * layersPer
        sum += stageBlocks * (2 * 9 * c * c) + 4 * c * c

        const stageType = downTypes ? String(downTypes[i] ?? '') : ''
        const stageUsesAttn = downTypes ? /CrossAttn|Attn/i.test(stageType) : false
        const tCount = Array.isArray(tfPerBlock)
          ? Number(tfPerBlock[i] ?? 0)
          : typeof tfPerBlock === 'number'
            ? tfPerBlock
            : 0
        if (stageUsesAttn && tCount > 0) {
          hasSpatialAttn = true
          // SpatialTransformer layer: self-attn (4c^2) + cross-attn (2c^2 + 2c*d_cross) + GEGLU FFN (12c^2)
          const perTfLayer = 18 * c * c + 2 * c * (crossDim > 0 ? crossDim : c)
          sum += stageBlocks * tCount * perTfLayer
        }
      }

      // Mid-block (2 ResNets + optional spatial attention) at bottleneck channels.
      if (downTypes && blockOut.length > 0) {
        const midC = Number(blockOut[blockOut.length - 1]) || 1280
        sum += 2 * (2 * 9 * midC * midC)
        const midTf = Array.isArray(tfPerBlock)
          ? Number(tfPerBlock[tfPerBlock.length - 1] ?? 0)
          : typeof tfPerBlock === 'number'
            ? tfPerBlock
            : 0
        if (midTf > 0 && /Attn/i.test(String(cfg.mid_block_type ?? 'CrossAttn'))) {
          hasSpatialAttn = true
          sum += midTf * (18 * midC * midC + 2 * midC * (crossDim > 0 ? crossDim : midC))
        }
      }

      const label = hasSpatialAttn ? 'unet_conv_attn(3x3 * C^2 + CrossAttn)' : 'unet_conv(sum(3x3 * C^2))'
      return { total: Math.max(1, Math.round(sum)), active: Math.max(1, Math.round(sum)), embed: 0, formulaLabel: label }
    }
    const C = v.C_base
    const total = Math.max(1, Math.round(blockLayers * 9 * C * C * 2))
    return { total, active: total, embed: 0, formulaLabel: 'conv_pyramid(L * 3x3 * C^2)' }
  }

  // Graph neural networks: message-passing edge/node linear layers (typically compact).
  if (fam === 'graph') {
    const dG = firstPositiveNumber(cfg, ['hidden_channels', 'hidden_size', 'dim'], 128)
    const total = Math.max(1, Math.round(blockLayers * 2 * dG * dG + dG * 64))
    return { total, active: total, embed: 0, formulaLabel: 'gnn_mp(L * 2 * d^2)' }
  }

  // Audio codecs / vocoders / acoustic frontends.
  if (fam === 'audio' && /vocoder|rvq|codec|encodec|dac|snac|wav/.test(id)) {
    const codebooks = firstPositiveNumber(cfg, ['num_quantizers', 'n_codebooks'], 8)
    const cbSize = firstPositiveNumber(cfg, ['codebook_size'], 1024)
    const total = Math.max(1, Math.round(codebooks * cbSize * Math.min(H, 512) + blockLayers * 3 * Math.min(H, 512) * Math.min(H, 512)))
    return { total, active: total, embed: codebooks * cbSize * Math.min(H, 512), formulaLabel: 'audio_codec(Q * K * D + conv)' }
  }

  // Spatial 3D fields / 3DGS / triplanes: compact MLPs or triplane grids.
  if (fam === 'spatial_3d') {
    const d3 = firstPositiveNumber(cfg, ['hidden_size', 'feature_dim', 'dim'], 256)
    const total = /gaussian|splat|nerf|sdf/.test(id)
      ? Math.max(1, Math.round(blockLayers * 2 * d3 * d3 + 3 * 64 * 64 * 32))
      : Math.max(1, Math.round(blockLayers * (4 * d3 * d3 + 2 * d3 * d3 * 2)))
    return { total, active: total, embed: 0, formulaLabel: 'spatial_3d(field + triplane)' }
  }

  // Scientific spectral operators (FNO / DeepONet): low-mode complex Fourier weights.
  if (fam === 'science_physics' && /fourier|fno|spectral|operator/.test(id)) {
    const modes = firstPositiveNumber(cfg, ['n_modes', 'modes'], 16)
    const width = firstPositiveNumber(cfg, ['hidden_channels', 'width', 'hidden_size'], 64)
    const total = Math.max(1, Math.round(blockLayers * (2 * modes * modes * width * width * 0.25 + width * width)))
    return { total, active: total, embed: 0, formulaLabel: 'fno_spectral(L * modes * W^2)' }
  }

  // Recommendation two-tower / ranking / session RNN.
  if (fam === 'recommendation') {
    const dR = firstPositiveNumber(cfg, ['embedding_dim', 'hidden_size', 'dim'], 128)
    const total = Math.max(1, Math.round(embed + blockLayers * 3 * dR * dR))
    return { total, active: total, embed, formulaLabel: 'recsys_tower(embed + L * 3 * d^2)' }
  }

  // Diffusion Transformer / MMDiT: dual-stream QKV + AdaLN modulation overhead.
  if (/mmdit|dit/.test(id)) {
    const adaln = 6 * H * H
    const total = Math.max(1, Math.round(L * (4 * H * H + 2 * H * I + adaln * 0.25) + embed))
    return { total, active: total, embed, formulaLabel: 'dit_block(L * (attn + ffn + adaln))' }
  }

  // Default sequence/attention/SSM/vision transformer estimator.
  const isSsm = /mamba|ssm|rnn|gru|lstm/.test(id)
  const blockCost = isSsm ? 6 * H * H + 2 * H * I : 4 * H * H + 2 * H * I
  const total = Math.max(1, Math.round(L * blockCost + embed))
  return {
    total,
    active: total,
    embed,
    formulaLabel: isSsm ? 'ssm_rnn(L * (state + ffn))' : 'transformer(L * (4H^2 + 2HI) + VH)',
  }
}
