/**
 * Interactive Tokenizer Comparison, Chat Template, and Prefill -> Decode KV-Cache timeline modal (`#195`).
 */
import { useEffect, useMemo, useState } from 'react'
import { fetchHfTokenizer, type LoadedHfTokenizer } from '../engine/tokenizer'
import { tokenizePrompt } from '../engine/semantic/flowSimulation'
import { simulateDecodeTimeline } from '../engine/inference/decodeSim'
import type { ArchSpec } from '../engine/spec'

interface Props {
  open: boolean
  onClose: () => void
  modelId: string
  spec: ArchSpec
  initialPrompt: string
}

function fmtBytes(n: number): string {
  if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`
  return `${n} B`
}

export function TokenizerDecodeModal({ open, onClose, modelId, spec, initialPrompt }: Props) {
  const [prompt, setPrompt] = useState(initialPrompt || 'The capital of France is')
  const [tab, setTab] = useState<'tokenizer' | 'decode'>('tokenizer')
  const [decodeSteps, setDecodeSteps] = useState(24)
  const [stepIdx, setStepIdx] = useState(0)
  const [speculative, setSpeculative] = useState(false)
  const [tokA, setTokA] = useState<LoadedHfTokenizer | null>(null)
  const [tokBId, setTokBId] = useState('openai-community/gpt2')
  const [tokB, setTokB] = useState<LoadedHfTokenizer | null>(null)

  useEffect(() => {
    if (!open) return
    const ctrl = new AbortController()
    fetchHfTokenizer(modelId, { signal: ctrl.signal }).then(res => {
      if (!ctrl.signal.aborted) setTokA(res)
    })
    return () => ctrl.abort()
  }, [open, modelId])

  useEffect(() => {
    if (!open || !tokBId.includes('/')) {
      setTokB(null)
      return
    }
    const ctrl = new AbortController()
    const t = window.setTimeout(() => {
      fetchHfTokenizer(tokBId.trim(), { signal: ctrl.signal }).then(res => {
        if (!ctrl.signal.aborted) setTokB(res)
      })
    }, 300)
    return () => {
      window.clearTimeout(t)
      ctrl.abort()
    }
  }, [open, tokBId])

  const encodedA = useMemo(() => {
    if (tokA) return tokA.encode(prompt)
    const sim = tokenizePrompt(prompt, spec)
    const words = prompt.trim() ? prompt.trim().split(/\s+/).length : 0
    return {
      tokens: sim.map((t, i) => ({ index: i, id: t.tokenId, text: t.text })),
      source: 'simulated_fallback' as const,
      modelType: 'simulated' as const,
      vocabSize: spec.vocab_size || 32000,
      fertilityWords: words > 0 ? Number((sim.length / words).toFixed(3)) : 0,
      fertilityChars: prompt.length > 0 ? Number((sim.length / prompt.length).toFixed(3)) : 0,
      warnings: ['HF tokenizer.json unavailable — showing simulated heuristic token IDs.'],
    }
  }, [tokA, prompt, spec])

  const encodedB = useMemo(() => (tokB ? tokB.encode(prompt) : null), [tokB, prompt])
  const chatPreview = useMemo(
    () => (tokA ? tokA.formatChat([{ role: 'user', content: prompt }]) : null),
    [tokA, prompt]
  )

  const decodeSim = useMemo(
    () =>
      simulateDecodeTimeline(spec, {
        promptTokens: Math.max(1, encodedA.tokens.length),
        decodeSteps,
        speculative,
      }),
    [spec, encodedA.tokens.length, decodeSteps, speculative]
  )
  const activeStep = decodeSim.steps[Math.min(stepIdx, decodeSim.steps.length - 1)]

  if (!open) return null

  return (
    <dialog open className="compare-modal" aria-label="Tokenizer and KV-cache simulator" onClick={e => e.target === e.currentTarget && onClose()}>
      <div className="compare-modal-card" style={{ maxWidth: '760px', width: '94vw' }}>
        <div className="compare-modal-header">
          <h3>Tokenizer &amp; Decode Simulator</h3>
          <button type="button" className="btn-pill" onClick={onClose}>Close</button>
        </div>
        <div className="compare-modal-body" style={{ display: 'grid', gap: '12px' }}>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="button" className={tab === 'tokenizer' ? 'btn-pill is-active' : 'btn-pill'} onClick={() => setTab('tokenizer')}>
              Tokenizer Compare
            </button>
            <button type="button" className={tab === 'decode' ? 'btn-pill is-active' : 'btn-pill'} onClick={() => setTab('decode')}>
              Decode &amp; KV-Cache
            </button>
          </div>

          <textarea
            value={prompt}
            onChange={e => setPrompt(e.target.value)}
            rows={2}
            aria-label="Prompt text"
            style={{ width: '100%', padding: '8px', borderRadius: '8px', border: '1px solid var(--border-subtle, #2E3442)', background: 'transparent', color: 'inherit' }}
          />

          {tab === 'tokenizer' && (
            <div style={{ display: 'grid', gap: '10px', fontSize: '13px' }}>
              <div>
                <strong>{modelId}</strong>{' '}
                <span>
                  ({encodedA.source === 'hf_tokenizer_json' ? `real ${encodedA.modelType}` : 'simulated fallback'}
                  {' · '}{encodedA.tokens.length} tokens · {encodedA.fertilityWords} tok/word · {encodedA.fertilityChars} tok/char)
                </span>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', marginTop: '6px' }}>
                  {encodedA.tokens.map(t => (
                    <span key={`${t.index}:${t.id}`} style={{ padding: '2px 6px', borderRadius: '4px', border: '1px solid var(--border-subtle, #2E3442)', fontFamily: 'monospace', fontSize: '11px' }}>
                      {t.text} <small style={{ opacity: 0.7 }}>#{t.id}</small>
                    </span>
                  ))}
                </div>
              </div>

              <div style={{ display: 'grid', gap: '4px' }}>
                <label>
                  Compare tokenizer repo:{' '}
                  <input
                    value={tokBId}
                    onChange={e => setTokBId(e.target.value)}
                    style={{ padding: '3px 6px', borderRadius: '6px', border: '1px solid var(--border-subtle, #2E3442)', background: 'transparent', color: 'inherit' }}
                  />
                </label>
                {encodedB && (
                  <div>
                    <strong>{tokBId}</strong> ({encodedB.modelType} · {encodedB.tokens.length} tokens · {encodedB.fertilityWords} tok/word)
                  </div>
                )}
              </div>

              {chatPreview && (
                <div>
                  <strong>Chat Template Preview:</strong>
                  <pre style={{ fontSize: '11px', overflowX: 'auto', padding: '6px', borderRadius: '6px', border: '1px solid var(--border-subtle, #2E3442)' }}>
                    {chatPreview.rendered}
                  </pre>
                </div>
              )}
            </div>
          )}

          {tab === 'decode' && activeStep && (
            <div style={{ display: 'grid', gap: '10px', fontSize: '13px' }}>
              <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
                <span>Mode: <strong>{decodeSim.mode}</strong></span>
                <label>
                  Decode steps:{' '}
                  <input type="number" min={4} max={128} value={decodeSteps} onChange={e => { setDecodeSteps(Number(e.target.value) || 16); setStepIdx(0) }} style={{ width: '64px' }} />
                </label>
                <label>
                  <input type="checkbox" checked={speculative} onChange={e => setSpeculative(e.target.checked)} /> Illustrative draft tree
                </label>
              </div>
              <input
                type="range"
                min={0}
                max={decodeSim.steps.length - 1}
                value={Math.min(stepIdx, decodeSim.steps.length - 1)}
                onChange={e => setStepIdx(Number(e.target.value))}
                aria-label="Decode timeline step"
              />
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '8px' }}>
                <div>Phase: <strong>{activeStep.phase}</strong> (step {activeStep.stepIndex})</div>
                <div>Seq length: <strong>{activeStep.seqLen}</strong></div>
                <div>KV cached: <strong>{activeStep.cachedTokens}</strong> ({activeStep.evictedTokens} evicted)</div>
                <div>KV cache: <strong>{fmtBytes(activeStep.kvCacheBytes)}</strong></div>
                <div>SSM state: <strong>{fmtBytes(activeStep.ssmStateBytes)}</strong></div>
                <div>Total state: <strong>{fmtBytes(activeStep.totalStateBytes)}</strong></div>
              </div>
              {activeStep.ropeAnglesRad && (
                <div style={{ fontFamily: 'monospace', fontSize: '11px' }}>
                  RoPE angle (rad): low={activeStep.ropeAnglesRad.lowFreq}, mid={activeStep.ropeAnglesRad.midFreq}, high={activeStep.ropeAnglesRad.highFreq}
                </div>
              )}
              {activeStep.speculativeDraft && (
                <div style={{ fontSize: '12px' }}>
                  Draft tree (illustrative): {activeStep.speculativeDraft.map(d => `${d.token} (${d.accepted ? 'accept' : 'reject'})`).join(' -> ')}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </dialog>
  )
}
