import { useState } from 'react'
import { JARGON_GLOSSARY } from './observatoryData'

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
