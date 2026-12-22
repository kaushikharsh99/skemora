import { useState } from 'react'
import {
  encodeBF16,
  JARGON_GLOSSARY,
  MEM_FORMATS,
  quantizeValue,
  type MemFormat,
} from './observatoryData'
import { observatoryAudio } from './observatoryAudio'

export function JargonTerm({ term, children }: { term: keyof typeof JARGON_GLOSSARY; children?: React.ReactNode }) {
  const [open, setOpen] = useState(false)
  const def = JARGON_GLOSSARY[term]
  if (!def) return <>{children ?? term}</>

  return (
    <span
      className="obs-jargon-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="obs-jargon-btn"
        aria-expanded={open}
        onClick={e => {
          e.stopPropagation()
          setOpen(v => !v)
          observatoryAudio.tick('toggle')
        }}
        onBlur={() => setOpen(false)}
        onKeyDown={e => {
          if (e.key === 'Escape') setOpen(false)
        }}
      >
        {children ?? term}
      </button>
      {open && (
        <span className="obs-jargon-pop" role="tooltip">
          <strong>{term}</strong>
          <span>{def}</span>
        </span>
      )}
    </span>
  )
}

export function BF16BitExplorer({
  value,
  memFormat,
  onMemFormatChange,
}: {
  value: number
  memFormat: MemFormat
  onMemFormatChange: (fmt: MemFormat) => void
}) {
  const bf = encodeBF16(value)
  const qVal = quantizeValue(value, memFormat)
  const activeFmt = MEM_FORMATS.find(f => f.id === memFormat) ?? MEM_FORMATS[0]

  return (
    <div className="obs-bf16-box" aria-label="16-bit BF16 memory representation">
      <div className="obs-bf16-head">
        <span>
          <code>{value >= 0 ? '+' : '−'}{Math.abs(value).toFixed(4)}</code> → <code>{bf.hex}</code>
        </span>
        <span className="obs-bf16-mem">
          596M × {activeFmt.bytesPerParam}B ≈ <strong>{activeFmt.totalGb.toFixed(2)} GB</strong>
        </span>
      </div>

      <div className="obs-bf16-bits" role="img" aria-label={`Sign ${bf.sign}, exponent ${bf.exp.join('')}, fraction ${bf.frac.join('')}`}>
        <div className="obs-bit-group">
          <div className="obs-bit-row">
            <span className={`obs-bit is-sign${memFormat === 'int4' ? '' : ''}`}>{bf.sign}</span>
          </div>
          <small>1 sign</small>
        </div>
        <div className="obs-bit-group">
          <div className="obs-bit-row">
            {bf.exp.map((b, i) => (
              <span key={`e-${i}`} className={`obs-bit is-exp${memFormat === 'int4' && i >= 3 ? ' is-dropped' : memFormat === 'fp8' && i >= 4 ? ' is-dropped' : ''}`}>{b}</span>
            ))}
          </div>
          <small>8 exp</small>
        </div>
        <div className="obs-bit-group">
          <div className="obs-bit-row">
            {bf.frac.map((b, i) => (
              <span key={`f-${i}`} className={`obs-bit is-frac${memFormat === 'int4' ? ' is-dropped' : memFormat === 'fp8' && i >= 3 ? ' is-dropped' : ''}`}>{b}</span>
            ))}
          </div>
          <small>7 frac</small>
        </div>
      </div>

      <div className="obs-seg obs-seg-compact" role="tablist" aria-label="Weight quantization format">
        {MEM_FORMATS.map(fmt => (
          <button
            key={fmt.id}
            type="button"
            role="tab"
            aria-selected={memFormat === fmt.id}
            className={memFormat === fmt.id ? 'is-active' : ''}
            onClick={() => {
              onMemFormatChange(fmt.id)
              observatoryAudio.tick('toggle')
            }}
          >
            {fmt.label}
          </button>
        ))}
      </div>

      <div className="obs-bf16-foot">
        <span>Rounded value: <code>{qVal >= 0 ? '+' : '−'}{Math.abs(qVal).toFixed(4)}</code></span>
        <small>{activeFmt.note}</small>
      </div>
    </div>
  )
}
