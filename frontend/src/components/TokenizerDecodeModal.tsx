/**
 * Interactive Tokenizer Comparison, Chat Template, and Prefill -> Decode KV-Cache timeline modal (`#195`).
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchHfTokenizer, type LoadedHfTokenizer } from '../engine/tokenizer'
import { tokenizePrompt } from '../engine/semantic/flowSimulation'
import { simulateDecodeTimeline } from '../engine/inference/decodeSim'
import type { ArchSpec } from '../engine/spec'
import { CloseIcon } from '../shared/ui/Icons'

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
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [prompt, setPrompt] = useState(initialPrompt || 'The capital of France is')
  const [tab, setTab] = useState<'tokenizer' | 'decode'>('tokenizer')
  const [decodeSteps, setDecodeSteps] = useState(24)
  const [stepIdx, setStepIdx] = useState(0)
  const [speculative, setSpeculative] = useState(false)
  const [tokA, setTokA] = useState<LoadedHfTokenizer | null>(null)
  const [tokBId, setTokBId] = useState('openai-community/gpt2')
  const [tokB, setTokB] = useState<LoadedHfTokenizer | null>(null)

  useEffect(() => {
    const dlg = dialogRef.current
    if (!dlg) return
    if (open) {
      if (!dlg.open) {
        if (typeof dlg.showModal === 'function') dlg.showModal()
        else dlg.setAttribute('open', '')
      }
    } else if (dlg.open) {
      if (typeof dlg.close === 'function') dlg.close()
      else dlg.removeAttribute('open')
    }
  }, [open])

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
    <dialog
      ref={dialogRef}
      className="compare-modal-backdrop"
      aria-label="Tokenizer and KV-cache simulator"
      onCancel={e => {
        e.preventDefault()
        onClose()
      }}
      onClick={e => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="compare-modal" style={{ maxWidth: '780px', height: 'auto', maxHeight: '86vh' }}>
        <div className="compare-modal-header">
          <h3>Tokenizer &amp; Decode Simulator</h3>
          <button type="button" className="btn-close-panel" onClick={onClose} aria-label="Close">
            <CloseIcon size={14} />
          </button>
        </div>

        <div className="compare-modal-body" style={{ display: 'grid', gap: '14px' }}>
          <div className="sim-mode-tabs" role="tablist" aria-label="Simulator mode">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'tokenizer'}
              className={`sim-mode-tab${tab === 'tokenizer' ? ' is-active' : ''}`}
              onClick={() => setTab('tokenizer')}
            >
              Tokenizer Compare
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'decode'}
              className={`sim-mode-tab${tab === 'decode' ? ' is-active' : ''}`}
              onClick={() => setTab('decode')}
            >
              Decode &amp; KV-Cache
            </button>
          </div>

          <textarea
            value={prompt}
            onChange={e => setPrompt(e.target.value)}
            rows={2}
            aria-label="Prompt text"
            style={{
              width: '100%',
              padding: '10px 12px',
              borderRadius: '8px',
              border: '1px solid var(--border-strong)',
              background: 'var(--bg-surface-subtle)',
              color: 'var(--text-main)',
              font: '500 13px/1.45 var(--font-sans)',
              resize: 'vertical',
            }}
          />

          {tab === 'tokenizer' && (
            <div style={{ display: 'grid', gap: '12px', fontSize: '13px', color: 'var(--text-main)' }}>
              <div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'baseline' }}>
                  <strong>{modelId}</strong>
                  <span style={{ color: 'var(--text-muted)', fontSize: '12px' }}>
                    {encodedA.source === 'hf_tokenizer_json' ? `real ${encodedA.modelType}` : 'simulated fallback'}
                    {' · '}{encodedA.tokens.length} tokens · {encodedA.fertilityWords} tok/word · {encodedA.fertilityChars} tok/char
                  </span>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '8px' }}>
                  {encodedA.tokens.map(t => (
                    <span
                      key={`${t.index}:${t.id}`}
                      style={{
                        padding: '3px 8px',
                        borderRadius: '6px',
                        background: 'var(--bg-surface-subtle)',
                        border: '1px solid var(--border-strong)',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '11.5px',
                        color: 'var(--text-main)',
                      }}
                    >
                      {t.text}{' '}
                      <small style={{ color: 'var(--text-muted)' }}>#{t.id}</small>
                    </span>
                  ))}
                </div>
              </div>

              <div style={{ display: 'grid', gap: '6px' }}>
                <label style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center', fontSize: '12.5px', color: 'var(--text-muted)' }}>
                  <span>Compare tokenizer repo</span>
                  <input
                    value={tokBId}
                    onChange={e => setTokBId(e.target.value)}
                    style={{
                      padding: '5px 10px',
                      minWidth: '220px',
                      borderRadius: '6px',
                      border: '1px solid var(--border-strong)',
                      background: 'var(--bg-surface-subtle)',
                      color: 'var(--text-main)',
                      font: '500 12px var(--font-mono)',
                    }}
                  />
                </label>
                {encodedB && (
                  <div style={{ fontSize: '12.5px', color: 'var(--text-muted)' }}>
                    <strong style={{ color: 'var(--text-main)' }}>{tokBId}</strong> ({encodedB.modelType} · {encodedB.tokens.length} tokens · {encodedB.fertilityWords} tok/word)
                  </div>
                )}
              </div>

              {chatPreview && (
                <div>
                  <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '4px' }}>
                    Chat Template Preview
                  </div>
                  <pre
                    style={{
                      margin: 0,
                      fontSize: '11.5px',
                      fontFamily: 'var(--font-mono)',
                      overflowX: 'auto',
                      padding: '8px 10px',
                      borderRadius: '6px',
                      background: 'var(--bg-surface-subtle)',
                      border: '1px solid var(--border-strong)',
                      color: 'var(--text-main)',
                    }}
                  >
                    {chatPreview.rendered}
                  </pre>
                </div>
              )}
            </div>
          )}

          {tab === 'decode' && activeStep && (
            <div style={{ display: 'grid', gap: '12px', fontSize: '13px', color: 'var(--text-main)' }}>
              <div style={{ display: 'flex', gap: '14px', alignItems: 'center', flexWrap: 'wrap', color: 'var(--text-muted)' }}>
                <span>Mode: <strong style={{ color: 'var(--text-main)' }}>{decodeSim.mode}</strong></span>
                <label style={{ display: 'inline-flex', gap: '6px', alignItems: 'center' }}>
                  <span>Decode steps</span>
                  <input
                    type="number"
                    min={4}
                    max={128}
                    value={decodeSteps}
                    onChange={e => { setDecodeSteps(Number(e.target.value) || 16); setStepIdx(0) }}
                    style={{
                      width: '64px',
                      padding: '4px 6px',
                      borderRadius: '6px',
                      border: '1px solid var(--border-strong)',
                      background: 'var(--bg-surface-subtle)',
                      color: 'var(--text-main)',
                      fontFamily: 'var(--font-mono)',
                    }}
                  />
                </label>
                <label style={{ display: 'inline-flex', gap: '6px', alignItems: 'center', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={speculative}
                    onChange={e => setSpeculative(e.target.checked)}
                    style={{ accentColor: 'var(--ui-primary)' }}
                  />
                  <span>Illustrative draft tree</span>
                </label>
              </div>
              <input
                type="range"
                min={0}
                max={decodeSim.steps.length - 1}
                value={Math.min(stepIdx, decodeSim.steps.length - 1)}
                onChange={e => setStepIdx(Number(e.target.value))}
                aria-label="Decode timeline step"
                style={{ width: '100%', accentColor: 'var(--ui-primary)', cursor: 'pointer' }}
              />
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(155px, 1fr))', gap: '8px' }}>
                {[
                  ['Phase', `${activeStep.phase} (step ${activeStep.stepIndex})`],
                  ['Seq length', String(activeStep.seqLen)],
                  ['KV cached', `${activeStep.cachedTokens} (${activeStep.evictedTokens} evicted)`],
                  ['KV cache', fmtBytes(activeStep.kvCacheBytes)],
                  ['SSM state', fmtBytes(activeStep.ssmStateBytes)],
                  ['Total state', fmtBytes(activeStep.totalStateBytes)],
                ].map(([lbl, val]) => (
                  <div
                    key={lbl}
                    style={{
                      padding: '8px 10px',
                      borderRadius: '8px',
                      background: 'var(--bg-surface-subtle)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '2px' }}>{lbl}</div>
                    <strong style={{ fontSize: '13px', fontFamily: 'var(--font-mono)', color: 'var(--text-main)' }}>{val}</strong>
                  </div>
                ))}
              </div>
              {activeStep.ropeAnglesRad && (
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '11.5px', color: 'var(--text-muted)' }}>
                  RoPE angle (rad): low={activeStep.ropeAnglesRad.lowFreq}, mid={activeStep.ropeAnglesRad.midFreq}, high={activeStep.ropeAnglesRad.highFreq}
                </div>
              )}
              {activeStep.speculativeDraft && (
                <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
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
