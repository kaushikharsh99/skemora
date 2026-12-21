import { useEffect, useRef, useState } from 'react'

export type StickerId =
  | 'mascot_attn_head'
  | 'mascot_kv_cache'
  | 'mascot_rope_spin'
  | 'mascot_moe_boss'
  | 'mascot_softmax_cool'
  | 'mascot_cls_star'
  | 'mascot_swiglu_gate'
  | 'mascot_rmsnorm_zen'
  | 'mascot_causal_mask'
  | 'mascot_mtp_peek'
  | 'mascot_oom_sweat'
  | 'mascot_grad_vanish'
  | 'mascot_grad_explode'
  | 'mascot_residual_bro'
  | 'mascot_overfit_kid'
  | 'mascot_dead_relu'
  | 'mascot_lora_tiny'
  | 'mascot_flash_zoom'
  | 'meme_one_more_head'
  | 'meme_on2_panic'
  | 'meme_vram_full'
  | 'meme_loss_vibes'
  | 'meme_attn_need'
  | 'meme_zero_weights'
  | 'meme_skip_saved'
  | 'meme_bf16'
  | 'meme_shape_err'
  | 'meme_128k_ctx'
  | 'meme_batch_one'
  | 'meme_brrr'
  | 'meme_no_future'
  | 'meme_zero_backend'
  | 'meme_dropout'
  | 'meme_dot_club'
  | 'meme_temp_zero'
  | 'meme_bias_false'

interface StickerMeta {
  title: string
  quip: string
}

const STICKER_META: Record<StickerId, StickerMeta> = {
  mascot_attn_head: { title: 'Attention Head', quip: 'Attending aggressively to token #3.' },
  mascot_kv_cache: { title: 'KV Cache', quip: 'Hoarding keys & values since token 0.' },
  mascot_rope_spin: { title: 'RoPE Spinner', quip: 'Rotated by m * theta. Slightly dizzy.' },
  mascot_moe_boss: { title: 'MoE Router', quip: '256 experts on call. Wakes up 8.' },
  mascot_softmax_cool: { title: 'Softmax', quip: 'Turns chaos into vibes that sum to 1.0.' },
  mascot_cls_star: { title: '[CLS] Token', quip: 'Watches the whole image, takes all credit.' },
  mascot_swiglu_gate: { title: 'SwiGLU Gate', quip: 'Letting only the good signals through.' },
  mascot_rmsnorm_zen: { title: 'RMSNorm', quip: 'Keeping activations calm before attention.' },
  mascot_causal_mask: { title: 'Causal Mask', quip: 'No peeking at future tokens!' },
  mascot_mtp_peek: { title: 'MTP Head', quip: 'Trying to predict t+2 already.' },
  mascot_oom_sweat: { title: 'CUDA OOM', quip: 'One extra newline away from OOM.' },
  mascot_grad_vanish: { title: 'Vanishing Grad', quip: 'Layer 1 never got the memo.' },
  mascot_grad_explode: { title: 'Exploding Grad', quip: 'Forgot gradient clipping for 1 step.' },
  mascot_residual_bro: { title: 'Residual Bro', quip: 'Shortcut lane saving deep nets since 2015.' },
  mascot_overfit_kid: { title: 'Overfit', quip: 'Memorized every typo in the dataset.' },
  mascot_dead_relu: { title: 'Dead ReLU', quip: 'Sleeping peacefully at 0.000 forever.' },
  mascot_lora_tiny: { title: 'LoRA r=8', quip: '0.1% params, 100% confidence.' },
  mascot_flash_zoom: { title: 'FlashAttention', quip: 'Same math, way less HBM crying.' },
  meme_one_more_head: { title: 'One More Head', quip: 'Adding another head always fixes it.' },
  meme_on2_panic: { title: 'O(N^2)', quip: 'Cute at 512 tokens. Spicy at 128k.' },
  meme_vram_full: { title: 'VRAM', quip: '79.9 / 80 GB — totally fine.' },
  meme_loss_vibes: { title: 'Training', quip: 'Loss went down. Vibes went up.' },
  meme_attn_need: { title: 'Classic', quip: 'Attention is all you need (+ RAM).' },
  meme_zero_weights: { title: 'Headers Only', quip: 'Reads exact shapes. 0 GB downloaded.' },
  meme_skip_saved: { title: 'Residual Rail', quip: 'x + f(x) saved my gradient today.' },
  meme_bf16: { title: 'BF16', quip: 'Dynamic range of FP32, half the drama.' },
  meme_shape_err: { title: 'Shape Error', quip: 'Expected [B, 16, T, 128], got sadness.' },
  meme_128k_ctx: { title: '128k Context', quip: 'Long memory, warm GPU.' },
  meme_batch_one: { title: 'Batch = 1', quip: 'Works on my laptop.' },
  meme_brrr: { title: 'MatMul', quip: 'Tensor cores go brrr.' },
  meme_no_future: { title: 'No Future', quip: 'Upper triangle masked to -inf.' },
  meme_zero_backend: { title: 'Client-Side', quip: 'Runs straight in your browser tab.' },
  meme_dropout: { title: 'Eval Mode', quip: 'dropout = 0.0. Game face on.' },
  meme_dot_club: { title: 'Dot Product', quip: 'Q * K^T / sqrt(d) — high vibes only.' },
  meme_temp_zero: { title: 'Temp = 0.0', quip: 'Zero creativity, maximum determinism.' },
  meme_bias_false: { title: 'No Bias', quip: 'Modern linear layers travel light.' },
}

export interface StickerProps {
  id: StickerId
  rotate?: number
  className?: string
}

/**
 * Chunky die-cut vinyl sticker / cartoon tensor mascot with zero gradients.
 * Springy hover lift + click-to-pop micro-quip tooltip.
 */
export function TensorSticker({ id, rotate = -4, className = '' }: StickerProps) {
  const [popped, setPopped] = useState(false)
  const timerRef = useRef<number | null>(null)
  const meta = STICKER_META[id]

  useEffect(() => {
    return () => {
      if (timerRef.current != null) window.clearTimeout(timerRef.current)
    }
  }, [])

  return (
    <button
      type="button"
      className={`tensor-sticker${popped ? ' is-popped' : ''} ${className}`}
      style={{ '--stk-rot': `${rotate}deg` } as React.CSSProperties}
      onClick={() => {
        setPopped(true)
        if (timerRef.current != null) window.clearTimeout(timerRef.current)
        timerRef.current = window.setTimeout(() => {
          setPopped(false)
          timerRef.current = null
        }, 1800)
      }}
      aria-label={`${meta.title}: ${meta.quip}`}
      title={`${meta.title} — ${meta.quip}`}
    >
      <span className="tensor-sticker-art">{renderStickerArt(id)}</span>
      {popped && (
        <span className="tensor-sticker-quip" role="status">
          {meta.quip}
        </span>
      )}
    </button>
  )
}

function renderStickerArt(id: StickerId) {
  switch (id) {
    /* ============ 18 CARTOON TENSOR MASCOTS ============ */
    case 'mascot_attn_head':
      return (
        <svg viewBox="0 0 112 96" width="104" height="89" fill="none">
          <g transform="translate(8 6)">
            {/* Die-cut sticker border silhouette */}
            <rect x="6" y="10" width="84" height="68" rx="18" fill="#ffffff" stroke="#0f172a" strokeWidth="3.5" />
            {/* 3D Top cap */}
            <polygon points="18,24 46,12 78,24 50,36" fill="#7796ff" stroke="#0f172a" strokeWidth="2.5" strokeLinejoin="round" />
            {/* Front face */}
            <polygon points="18,24 50,36 50,66 18,54" fill="#4d73f5" stroke="#0f172a" strokeWidth="2.5" strokeLinejoin="round" />
            {/* Right depth face */}
            <polygon points="50,36 78,24 78,54 50,66" fill="#2844a8" stroke="#0f172a" strokeWidth="2.5" strokeLinejoin="round" />
            {/* Orange 256-cell fin / antenna */}
            <line x1="46" y1="14" x2="46" y2="2" stroke="#ff8c32" strokeWidth="4" strokeLinecap="round" />
            <circle cx="46" cy="2" r="5" fill="#ff9a3c" stroke="#0f172a" strokeWidth="2" />
            {/* Cute eyes on front face */}
            <circle cx="28" cy="40" r="4" fill="#ffffff" />
            <circle cx="29" cy="40" r="2" fill="#0f172a" />
            <circle cx="41" cy="44" r="4" fill="#ffffff" />
            <circle cx="42" cy="44" r="2" fill="#0f172a" />
            {/* Happy grin */}
            <path d="M27 50 Q35 56 41 53" stroke="#ffffff" strokeWidth="2.4" strokeLinecap="round" />
            {/* Orange cell grid accent on right */}
            <line x1="64" y1="30" x2="64" y2="60" stroke="#ff9a3c" strokeWidth="2" />
            <rect x="20" y="64" width="56" height="16" rx="8" fill="#ff8c32" stroke="#0f172a" strokeWidth="2.2" />
            <text x="48" y="75.5" textAnchor="middle" fill="#1a0b03" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">Q*K^T</text>
          </g>
        </svg>
      )

    case 'mascot_kv_cache':
      return (
        <svg viewBox="0 0 116 96" width="108" height="89" fill="none">
          <g transform="translate(6 6)">
            <rect x="4" y="6" width="96" height="72" rx="16" fill="#1cc495" stroke="#ffffff" strokeWidth="4" />
            <rect x="4" y="6" width="96" height="72" rx="16" fill="#1cc495" stroke="#0f172a" strokeWidth="2.5" />
            {/* Stacked mini token cards popping out */}
            <rect x="16" y="14" width="22" height="18" rx="4" fill="#f5c526" stroke="#0f172a" strokeWidth="2" transform="rotate(-10 27 23)" />
            <rect x="42" y="12" width="22" height="18" rx="4" fill="#ed5da0" stroke="#0f172a" strokeWidth="2" transform="rotate(6 53 21)" />
            <rect x="66" y="15" width="22" height="18" rx="4" fill="#4d73f5" stroke="#0f172a" strokeWidth="2" transform="rotate(11 77 24)" />
            {/* Bag front */}
            <rect x="14" y="28" width="76" height="40" rx="10" fill="#0d8f6b" stroke="#0f172a" strokeWidth="2.4" />
            {/* Sleepy happy eyes */}
            <path d="M32 45 Q38 40 44 45" stroke="#0f172a" strokeWidth="2.6" strokeLinecap="round" />
            <path d="M60 45 Q66 40 72 45" stroke="#0f172a" strokeWidth="2.6" strokeLinecap="round" />
            <circle cx="29" cy="51" r="3" fill="#ff9a3c" />
            <circle cx="75" cy="51" r="3" fill="#ff9a3c" />
            <text x="52" y="61" textAnchor="middle" fill="#ffffff" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">KV CACHE</text>
          </g>
        </svg>
      )

    case 'mascot_rope_spin':
      return (
        <svg viewBox="0 0 104 104" width="94" height="94" fill="none">
          <circle cx="52" cy="52" r="46" fill="#986bf0" stroke="#ffffff" strokeWidth="4" />
          <circle cx="52" cy="52" r="43" fill="#986bf0" stroke="#0f172a" strokeWidth="2.6" />
          {/* Spiral rotation arrows */}
          <path d="M52 18 A34 34 0 1 1 20 62" stroke="#f5c526" strokeWidth="4" strokeLinecap="round" />
          <polygon points="15,57 27,59 19,69" fill="#f5c526" />
          <circle cx="52" cy="48" r="21" fill="#cbb2ff" stroke="#0f172a" strokeWidth="2.4" />
          {/* Dizzy eyes */}
          <circle cx="44" cy="45" r="4.2" fill="#0f172a" />
          <circle cx="45" cy="44" r="1.4" fill="#ffffff" />
          <circle cx="60" cy="45" r="4.2" fill="#0f172a" />
          <circle cx="61" cy="44" r="1.4" fill="#ffffff" />
          <path d="M46 56 Q52 60 58 56" stroke="#0f172a" strokeWidth="2.2" strokeLinecap="round" />
          <rect x="20" y="71" width="64" height="17" rx="8.5" fill="#0f172a" />
          <text x="52" y="83" textAnchor="middle" fill="#f5c526" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">ROPE SPIN</text>
        </svg>
      )

    case 'mascot_moe_boss':
      return (
        <svg viewBox="0 0 120 94" width="110" height="86" fill="none">
          <rect x="6" y="10" width="108" height="74" rx="18" fill="#ffb447" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="10" width="108" height="74" rx="18" fill="#ffb447" stroke="#0f172a" strokeWidth="2.6" />
          {/* Router mini crown */}
          <polygon points="44,24 49,13 60,22 71,13 76,24" fill="#f5c526" stroke="#0f172a" strokeWidth="2" strokeLinejoin="round" />
          {/* 4 tiny expert cubes (2 lit, 2 dimmed) */}
          <rect x="18" y="32" width="17" height="17" rx="4" fill="#4d73f5" stroke="#0f172a" strokeWidth="2" />
          <rect x="40" y="32" width="17" height="17" rx="4" fill="#fff3da" stroke="#0f172a" strokeWidth="2" />
          <rect x="62" y="32" width="17" height="17" rx="4" fill="#ed5da0" stroke="#0f172a" strokeWidth="2" />
          <rect x="84" y="32" width="17" height="17" rx="4" fill="#fff3da" stroke="#0f172a" strokeWidth="2" />
          {/* Cool dots on active experts */}
          <circle cx="24" cy="39" r="2" fill="#fff" />
          <circle cx="30" cy="39" r="2" fill="#fff" />
          <circle cx="68" cy="39" r="2" fill="#fff" />
          <circle cx="74" cy="39" r="2" fill="#fff" />
          <rect x="18" y="56" width="84" height="20" rx="8" fill="#0f172a" />
          <text x="60" y="69.5" textAnchor="middle" fill="#ffb447" fontSize="10" fontWeight="900" fontFamily="ui-monospace, monospace">TOP-8 / 256</text>
        </svg>
      )

    case 'mascot_softmax_cool':
      return (
        <svg viewBox="0 0 116 90" width="108" height="84" fill="none">
          <rect x="6" y="6" width="104" height="78" rx="16" fill="#fff3da" stroke="#0f172a" strokeWidth="3" />
          {/* Bar chart body */}
          <rect x="18" y="42" width="13" height="22" rx="3" fill="#4d73f5" stroke="#0f172a" strokeWidth="1.8" />
          <rect x="35" y="20" width="13" height="44" rx="3" fill="#ff8c32" stroke="#0f172a" strokeWidth="1.8" />
          <rect x="52" y="30" width="13" height="34" rx="3" fill="#1cc495" stroke="#0f172a" strokeWidth="1.8" />
          <rect x="69" y="50" width="13" height="14" rx="3" fill="#ed5da0" stroke="#0f172a" strokeWidth="1.8" />
          <rect x="86" y="38" width="12" height="26" rx="3" fill="#986bf0" stroke="#0f172a" strokeWidth="1.8" />
          {/* Deal-with-it sunglasses */}
          <rect x="28" y="28" width="26" height="11" rx="3" fill="#0f172a" />
          <rect x="62" y="28" width="26" height="11" rx="3" fill="#0f172a" />
          <line x1="54" y1="32" x2="62" y2="32" stroke="#0f172a" strokeWidth="3.5" />
          <line x1="32" y1="31" x2="36" y2="35" stroke="#ffffff" strokeWidth="2" />
          <line x1="66" y1="31" x2="70" y2="35" stroke="#ffffff" strokeWidth="2" />
          <text x="58" y="76" textAnchor="middle" fill="#963409" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">SUM = 1.00</text>
        </svg>
      )

    case 'mascot_cls_star':
      return (
        <svg viewBox="0 0 100 96" width="92" height="88" fill="none">
          <polygon
            points="50,4 61,32 92,34 68,53 76,84 50,67 24,84 32,53 8,34 39,32"
            fill="#f5c526"
            stroke="#ffffff"
            strokeWidth="5"
            strokeLinejoin="round"
          />
          <polygon
            points="50,7 60,33 89,35 66,53 74,81 50,65 26,81 34,53 11,35 40,33"
            fill="#f5c526"
            stroke="#0f172a"
            strokeWidth="2.6"
            strokeLinejoin="round"
          />
          <circle cx="42" cy="46" r="3.4" fill="#0f172a" />
          <circle cx="58" cy="46" r="3.4" fill="#0f172a" />
          <path d="M44 54 Q50 60 56 54" stroke="#0f172a" strokeWidth="2.4" strokeLinecap="round" />
          <rect x="28" y="64" width="44" height="17" rx="8.5" fill="#0f172a" />
          <text x="50" y="76" textAnchor="middle" fill="#f5c526" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">[CLS]</text>
        </svg>
      )

    case 'mascot_swiglu_gate':
      return (
        <svg viewBox="0 0 124 84" width="114" height="77" fill="none">
          <rect x="5" y="6" width="114" height="72" rx="16" fill="#ed5da0" stroke="#ffffff" strokeWidth="4" />
          <rect x="5" y="6" width="114" height="72" rx="16" fill="#ed5da0" stroke="#0f172a" strokeWidth="2.5" />
          <rect x="15" y="16" width="94" height="32" rx="9" fill="#ffe6f2" stroke="#0f172a" strokeWidth="2.2" />
          <path d="M22 40 C36 40, 44 40, 56 32 C68 24, 78 20, 100 20" stroke="#b02d6c" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx="62" cy="29" r="5" fill="#f5c526" stroke="#0f172a" strokeWidth="2" />
          <text x="62" y="66" textAnchor="middle" fill="#ffffff" fontSize="11" fontWeight="900" fontFamily="ui-monospace, monospace">SwiGLU!</text>
        </svg>
      )

    case 'mascot_rmsnorm_zen':
      return (
        <svg viewBox="0 0 116 86" width="106" height="79" fill="none">
          <rect x="6" y="6" width="104" height="74" rx="22" fill="#4d73f5" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="6" width="104" height="74" rx="22" fill="#4d73f5" stroke="#0f172a" strokeWidth="2.5" />
          {/* Balancing scale bar */}
          <line x1="26" y1="30" x2="90" y2="30" stroke="#f5c526" strokeWidth="4" strokeLinecap="round" />
          <polygon points="58,30 48,48 68,48" fill="#ffb447" stroke="#0f172a" strokeWidth="2" strokeLinejoin="round" />
          <circle cx="30" cy="39" r="7" fill="#1cc495" stroke="#0f172a" strokeWidth="2" />
          <circle cx="86" cy="39" r="7" fill="#1cc495" stroke="#0f172a" strokeWidth="2" />
          <text x="58" y="68" textAnchor="middle" fill="#ffffff" fontSize="10.5" fontWeight="900" fontFamily="ui-monospace, monospace">RMS = 1.0</text>
        </svg>
      )

    case 'mascot_causal_mask':
      return (
        <svg viewBox="0 0 120 80" width="112" height="75" fill="none">
          <rect x="4" y="6" width="112" height="68" rx="18" fill="#0f172a" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="108" height="64" rx="16" fill="#152138" stroke="#ff9442" strokeWidth="2.6" />
          {/* Triangular mask mini-grid */}
          <rect x="20" y="18" width="9" height="9" rx="2" fill="#1cc495" />
          <rect x="31" y="18" width="9" height="9" rx="2" fill="#334155" />
          <rect x="42" y="18" width="9" height="9" rx="2" fill="#334155" />
          <rect x="20" y="29" width="9" height="9" rx="2" fill="#4d73f5" />
          <rect x="31" y="29" width="9" height="9" rx="2" fill="#1cc495" />
          <rect x="42" y="29" width="9" height="9" rx="2" fill="#334155" />
          <rect x="20" y="40" width="9" height="9" rx="2" fill="#4d73f5" />
          <rect x="31" y="40" width="9" height="9" rx="2" fill="#4d73f5" />
          <rect x="42" y="40" width="9" height="9" rx="2" fill="#ff9442" />
          {/* Eyes peeking */}
          <text x="80" y="34" textAnchor="middle" fill="#ff9442" fontSize="11" fontWeight="900" fontFamily="ui-monospace, monospace">NO</text>
          <text x="80" y="48" textAnchor="middle" fill="#ffffff" fontSize="10" fontWeight="900" fontFamily="ui-monospace, monospace">PEEK!</text>
          <text x="60" y="64" textAnchor="middle" fill="#94a3b8" fontSize="8" fontWeight="700" fontFamily="ui-monospace, monospace">UPPER = -INF</text>
        </svg>
      )

    case 'mascot_mtp_peek':
      return (
        <svg viewBox="0 0 112 86" width="102" height="78" fill="none">
          <rect x="6" y="10" width="100" height="68" rx="34" fill="#23bf98" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="10" width="100" height="68" rx="34" fill="#23bf98" stroke="#0f172a" strokeWidth="2.6" />
          {/* Crystal eyes */}
          <circle cx="38" cy="38" r="10" fill="#ffffff" stroke="#0f172a" strokeWidth="2.2" />
          <circle cx="41" cy="38" r="4.5" fill="#0f172a" />
          <circle cx="74" cy="38" r="10" fill="#ffffff" stroke="#0f172a" strokeWidth="2.2" />
          <circle cx="77" cy="38" r="4.5" fill="#0f172a" />
          <rect x="24" y="54" width="64" height="16" rx="8" fill="#0f172a" />
          <text x="56" y="65.5" textAnchor="middle" fill="#6ee7c8" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">MTP t+2</text>
        </svg>
      )

    case 'mascot_oom_sweat':
      return (
        <svg viewBox="0 0 112 90" width="102" height="82" fill="none">
          <rect x="6" y="8" width="100" height="74" rx="18" fill="#ed5da0" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="100" height="74" rx="18" fill="#ed5da0" stroke="#0f172a" strokeWidth="2.6" />
          <circle cx="38" cy="36" r="5" fill="#0f172a" />
          <circle cx="36" cy="34" r="1.6" fill="#ffffff" />
          <circle cx="70" cy="36" r="5" fill="#0f172a" />
          <circle cx="68" cy="34" r="1.6" fill="#ffffff" />
          <path d="M42 50 Q54 42 66 50" stroke="#0f172a" strokeWidth="2.8" strokeLinecap="round" />
          <path d="M88 18 Q95 30 88 35 Q81 30 88 18 Z" fill="#60a5fa" stroke="#0f172a" strokeWidth="2" />
          <rect x="18" y="58" width="76" height="16" rx="8" fill="#0f172a" />
          <text x="56" y="69.5" textAnchor="middle" fill="#ffd6e9" fontSize="9" fontWeight="900" fontFamily="ui-monospace, monospace">CUDA OOM</text>
        </svg>
      )

    case 'mascot_grad_vanish':
      return (
        <svg viewBox="0 0 108 86" width="98" height="78" fill="none">
          <rect x="6" y="8" width="96" height="70" rx="20" fill="#cbd5e1" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="96" height="70" rx="20" fill="#cbd5e1" stroke="#0f172a" strokeWidth="2.5" strokeDasharray="5 3" />
          <circle cx="38" cy="34" r="3.4" fill="#0f172a" />
          <circle cx="70" cy="34" r="3.4" fill="#0f172a" />
          <path d="M39 48 L47 44 L54 49 L61 44 L69 48" stroke="#0f172a" strokeWidth="2.3" strokeLinecap="round" fill="none" />
          <rect x="18" y="55" width="72" height="15" rx="7.5" fill="#0f172a" />
          <text x="54" y="66" textAnchor="middle" fill="#cbd5e1" fontSize="9" fontWeight="900" fontFamily="ui-monospace, monospace">GRAD 1e-9</text>
        </svg>
      )

    case 'mascot_grad_explode':
      return (
        <svg viewBox="0 0 116 86" width="106" height="79" fill="none">
          <polygon
            points="58,4 70,18 96,10 90,29 112,41 90,52 96,72 70,64 58,81 45,64 19,72 26,52 4,41 26,29 19,10 45,18"
            fill="#ffb447"
            stroke="#ffffff"
            strokeWidth="4.5"
            strokeLinejoin="round"
          />
          <polygon
            points="58,8 69,21 92,14 86,31 107,41 86,50 92,68 69,61 58,76 46,61 23,68 29,50 9,41 29,31 23,14 46,21"
            fill="#ff8c32"
            stroke="#0f172a"
            strokeWidth="2.4"
            strokeLinejoin="round"
          />
          <circle cx="44" cy="37" r="6" fill="#ffffff" stroke="#0f172a" strokeWidth="2" />
          <circle cx="44" cy="37" r="2.2" fill="#0f172a" />
          <circle cx="72" cy="37" r="6" fill="#ffffff" stroke="#0f172a" strokeWidth="2" />
          <circle cx="72" cy="37" r="2.2" fill="#0f172a" />
          <rect x="33" y="48" width="50" height="15" rx="7.5" fill="#0f172a" />
          <text x="58" y="59" textAnchor="middle" fill="#ffd080" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">NaN!</text>
        </svg>
      )

    case 'mascot_residual_bro':
      return (
        <svg viewBox="0 0 116 88" width="106" height="80" fill="none">
          <rect x="6" y="10" width="104" height="70" rx="18" fill="#1cc495" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="10" width="104" height="70" rx="18" fill="#1cc495" stroke="#0f172a" strokeWidth="2.6" />
          <path d="M20 50 Q58 8 96 42" stroke="#f5c526" strokeWidth="4.5" strokeLinecap="round" fill="none" />
          <polygon points="91,34 101,46 86,47" fill="#f5c526" stroke="#0f172a" strokeWidth="1.6" strokeLinejoin="round" />
          <path d="M36 44 Q42 39 48 44" stroke="#0f172a" strokeWidth="2.6" strokeLinecap="round" />
          <circle cx="72" cy="42" r="3.6" fill="#0f172a" />
          <rect x="20" y="55" width="76" height="16" rx="8" fill="#0f172a" />
          <text x="58" y="66.5" textAnchor="middle" fill="#6ee7c8" fontSize="9.5" fontWeight="900" fontFamily="ui-monospace, monospace">SKIP BRO</text>
        </svg>
      )

    case 'mascot_overfit_kid':
      return (
        <svg viewBox="0 0 116 88" width="106" height="80" fill="none">
          <rect x="6" y="8" width="104" height="72" rx="18" fill="#986bf0" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="104" height="72" rx="18" fill="#986bf0" stroke="#0f172a" strokeWidth="2.6" />
          <circle cx="40" cy="34" r="4.5" fill="#0f172a" />
          <circle cx="38.5" cy="32.5" r="1.5" fill="#ffffff" />
          <path d="M64 34 Q71 28 78 34" stroke="#0f172a" strokeWidth="2.8" strokeLinecap="round" />
          <path d="M44 45 Q58 55 72 43" stroke="#0f172a" strokeWidth="2.6" strokeLinecap="round" />
          <rect x="16" y="56" width="84" height="16" rx="8" fill="#0f172a" />
          <text x="58" y="67.5" textAnchor="middle" fill="#f5c526" fontSize="8.8" fontWeight="900" fontFamily="ui-monospace, monospace">100% / 42%</text>
        </svg>
      )

    case 'mascot_dead_relu':
      return (
        <svg viewBox="0 0 112 84" width="102" height="77" fill="none">
          <rect x="6" y="8" width="100" height="68" rx="18" fill="#e2e8f0" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="100" height="68" rx="18" fill="#e2e8f0" stroke="#0f172a" strokeWidth="2.5" />
          <line x1="28" y1="34" x2="44" y2="34" stroke="#0f172a" strokeWidth="3" strokeLinecap="round" />
          <line x1="68" y1="34" x2="84" y2="34" stroke="#0f172a" strokeWidth="3" strokeLinecap="round" />
          <path d="M22 48 L56 48 L88 26" stroke="#dc2626" strokeWidth="2.6" strokeLinecap="round" fill="none" opacity="0.45" />
          <rect x="20" y="53" width="72" height="16" rx="8" fill="#0f172a" />
          <text x="56" y="64.5" textAnchor="middle" fill="#94a3b8" fontSize="9" fontWeight="900" fontFamily="ui-monospace, monospace">DEAD ReLU</text>
        </svg>
      )

    case 'mascot_lora_tiny':
      return (
        <svg viewBox="0 0 112 88" width="102" height="80" fill="none">
          <rect x="8" y="20" width="96" height="60" rx="14" fill="#4d73f5" stroke="#ffffff" strokeWidth="4" />
          <rect x="8" y="20" width="96" height="60" rx="14" fill="#4d73f5" stroke="#0f172a" strokeWidth="2.5" />
          <rect x="52" y="6" width="46" height="34" rx="10" fill="#ed5da0" stroke="#ffffff" strokeWidth="3.5" />
          <rect x="52" y="6" width="46" height="34" rx="10" fill="#ed5da0" stroke="#0f172a" strokeWidth="2.2" />
          <circle cx="66" cy="21" r="2.8" fill="#0f172a" />
          <circle cx="84" cy="21" r="2.8" fill="#0f172a" />
          <path d="M70 29 Q75 33 80 29" stroke="#0f172a" strokeWidth="2" strokeLinecap="round" />
          <text x="48" y="58" textAnchor="middle" fill="#ffffff" fontSize="10" fontWeight="900" fontFamily="ui-monospace, monospace">LoRA r=8</text>
        </svg>
      )

    case 'mascot_flash_zoom':
      return (
        <svg viewBox="0 0 116 86" width="106" height="79" fill="none">
          <rect x="6" y="8" width="104" height="70" rx="20" fill="#4d73f5" stroke="#ffffff" strokeWidth="4" />
          <rect x="6" y="8" width="104" height="70" rx="20" fill="#4d73f5" stroke="#0f172a" strokeWidth="2.6" />
          <polygon points="62,14 40,44 56,44 50,68 76,36 58,36" fill="#f5c526" stroke="#0f172a" strokeWidth="2.2" strokeLinejoin="round" />
          <line x1="16" y1="30" x2="34" y2="30" stroke="#7dd3fc" strokeWidth="3" strokeLinecap="round" />
          <line x1="14" y1="42" x2="28" y2="42" stroke="#7dd3fc" strokeWidth="3" strokeLinecap="round" />
          <rect x="18" y="55" width="80" height="16" rx="8" fill="#0f172a" />
          <text x="58" y="66.5" textAnchor="middle" fill="#f5c526" fontSize="9.2" fontWeight="900" fontFamily="ui-monospace, monospace">FLASH ATTN</text>
        </svg>
      )

    /* ============ 20 VIBRANT DIE-CUT MEME STICKERS ============ */
    case 'meme_one_more_head':
      return pillSticker('#ff8c32', '#1a0b03', 'just 1 more head', 'trust the process')
    case 'meme_on2_panic':
      return badgeSticker('#ed5da0', '#ffffff', 'O(N^2)', 'panic mode')
    case 'meme_vram_full':
      return meterSticker('#dc2626', '#fef2f2', 'VRAM 79.9/80G')
    case 'meme_loss_vibes':
      return pillSticker('#1cc495', '#04241c', 'loss down', 'vibes up')
    case 'meme_attn_need':
      return ticketSticker('#4d73f5', '#ffffff', 'ATTENTION IS ALL U NEED')
    case 'meme_zero_weights':
      return stampSticker('#067660', '#e2fbef', '0 GB WEIGHTS')
    case 'meme_skip_saved':
      return pillSticker('#986bf0', '#ffffff', 'x + f(x)', 'saved my grad')
    case 'meme_bf16':
      return badgeSticker('#f5c526', '#2b1f00', 'BF16', 'gang')
    case 'meme_shape_err':
      return burstSticker('#ed5da0', '#ffffff', 'SHAPE!')
    case 'meme_128k_ctx':
      return pillSticker('#0f172a', '#ffb87d', '128k ctx', 'gpu toasty')
    case 'meme_batch_one':
      return stampSticker('#1cc495', '#063327', 'BATCH = 1')
    case 'meme_brrr':
      return pillSticker('#ff9a3c', '#291202', 'matmul go brrr', 'bf16 cores')
    case 'meme_no_future':
      return ticketSticker('#0f172a', '#6ee7c8', 'FUTURE = -INFINITY')
    case 'meme_zero_backend':
      return pillSticker('#4d73f5', '#ffffff', 'zero backend', 'pure browser')
    case 'meme_dropout':
      return badgeSticker('#1cc495', '#04241c', 'p=0.0', 'eval mode')
    case 'meme_dot_club':
      return stampSticker('#c74c14', '#fff0e5', 'DOT PROD CLUB')
    case 'meme_temp_zero':
      return pillSticker('#f5c526', '#2b1f00', 'temp = 0.0', 'boring but right')
    case 'meme_bias_false':
      return stampSticker('#4d73f5', '#e6edff', 'BIAS = FALSE')
  }
}

function pillSticker(bg: string, fg: string, line1: string, line2: string) {
  return (
    <span className="stk-pill" style={{ background: bg, color: fg }}>
      <strong>{line1}</strong>
      <small>{line2}</small>
    </span>
  )
}

function badgeSticker(bg: string, fg: string, big: string, sub: string) {
  return (
    <span className="stk-badge" style={{ background: bg, color: fg }}>
      <strong>{big}</strong>
      <small>{sub}</small>
    </span>
  )
}

function ticketSticker(bg: string, fg: string, text: string) {
  return (
    <span className="stk-ticket" style={{ background: bg, color: fg }}>
      {text}
    </span>
  )
}

function stampSticker(border: string, bg: string, text: string) {
  return (
    <span className="stk-stamp" style={{ borderColor: border, background: bg, color: border }}>
      {text}
    </span>
  )
}

function meterSticker(fill: string, bg: string, label: string) {
  return (
    <span className="stk-meter" style={{ background: bg, borderColor: fill }}>
      <span className="stk-meter-label" style={{ color: fill }}>{label}</span>
      <span className="stk-meter-track">
        <span className="stk-meter-fill" style={{ width: '97%', background: fill }} />
      </span>
    </span>
  )
}

function burstSticker(bg: string, fg: string, label: string) {
  return (
    <svg viewBox="0 0 112 72" width="102" height="66" fill="none">
      <polygon
        points="56,3 69,17 94,10 88,30 109,40 87,48 93,68 68,58 56,70 43,58 19,67 24,48 3,39 24,29 19,11 43,18"
        fill={bg}
        stroke="#ffffff"
        strokeWidth="4"
        strokeLinejoin="round"
      />
      <polygon
        points="56,6 68,19 91,13 85,31 105,40 84,47 89,65 67,56 56,67 44,56 22,64 27,47 7,39 27,30 22,13 44,20"
        fill={bg}
        stroke="#0f172a"
        strokeWidth="2.4"
        strokeLinejoin="round"
      />
      <text x="56" y="42" textAnchor="middle" fill={fg} fontSize="13.5" fontWeight="900" fontFamily="ui-monospace, monospace">
        {label}
      </text>
    </svg>
  )
}
