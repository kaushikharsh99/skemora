import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'

export type SemanticAccent = 'weight' | 'act' | 'agg' | 'adapter'

const ACCENT_CSS: Record<SemanticAccent, string> = {
  weight: 'var(--tensor-weight)',
  act: 'var(--tensor-act)',
  agg: 'var(--tensor-agg)',
  adapter: 'var(--tensor-adapter)',
}

interface AnimatedChapterCardProps {
  accent: SemanticAccent
  kicker: string
  titleId: string
  titleLead: React.ReactNode
  titleItalic: string
  wide?: boolean
  reducedMotion?: boolean
  children: React.ReactNode
}

/**
 * High-craft chapter card with:
 * - Semantic 2px left rail (scaleY reveal)
 * - Subtle top-edge specular sheen sweep on activation
 * - Pulsing 5px status dot beside eyebrow kicker
 * - Staggered masked headline & italic serif reveal
 */
export function AnimatedChapterCard({
  accent,
  kicker,
  titleId,
  titleLead,
  titleItalic,
  wide = false,
  reducedMotion = false,
  children,
}: AnimatedChapterCardProps) {
  const accentColor = ACCENT_CSS[accent]
  const dur = reducedMotion ? 0 : 0.42
  const easeOutExpo = [0.16, 1, 0.3, 1] as const

  return (
    <article
      className={`obs-card obs-panel obs-anim-card${wide ? ' obs-card-wide' : ''}`}
      aria-labelledby={titleId}
      style={{ '--card-accent': accentColor } as React.CSSProperties}
    >
      <span className="obs-card-fx" aria-hidden="true">
        <motion.span
          className="obs-card-accent-rail"
          initial={reducedMotion ? false : { scaleY: 0 }}
          animate={{ scaleY: 1 }}
          transition={{ duration: reducedMotion ? 0 : 0.52, ease: easeOutExpo }}
        />
        <motion.span
          className="obs-card-sheen"
          initial={reducedMotion ? false : { x: '-100%', opacity: 0.7 }}
          animate={{ x: '160%', opacity: 0 }}
          transition={{ duration: reducedMotion ? 0 : 0.85, ease: easeOutExpo }}
        />
      </span>

      <motion.span
        className="obs-card-kicker obs-kicker-live"
        initial={reducedMotion ? false : { opacity: 0, x: -8 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ duration: dur * 0.75, ease: easeOutExpo }}
      >
        <span className="obs-kicker-dot" aria-hidden="true" />
        {kicker}
      </motion.span>

      <h2 id={titleId} className="obs-masked-h2">
        <span className="obs-mask-line">
          <motion.span
            className="obs-mask-inner"
            initial={reducedMotion ? false : { y: 18, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ duration: dur, delay: reducedMotion ? 0 : 0.05, ease: easeOutExpo }}
          >
            {titleLead}{' '}
          </motion.span>
        </span>
        <span className="obs-mask-line">
          <motion.em
            className="obs-italic obs-mask-inner obs-italic-glow"
            initial={reducedMotion ? false : { y: 18, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ duration: dur, delay: reducedMotion ? 0 : 0.12, ease: easeOutExpo }}
          >
            {titleItalic}
          </motion.em>
        </span>
      </h2>

      <motion.div
        className="obs-card-body"
        initial={reducedMotion ? false : { opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: dur, delay: reducedMotion ? 0 : 0.16, ease: easeOutExpo }}
      >
        {children}
      </motion.div>
    </article>
  )
}

/**
 * Shared spring-physics segmented tab bar using Framer Motion layoutId pill glider.
 */
export function SpringSegmentedTabs<T extends string>({
  layoutId,
  ariaLabel,
  items,
  value,
  onChange,
  compact = true,
  className = '',
}: {
  layoutId: string
  ariaLabel: string
  items: ReadonlyArray<{ id: T; label: string }>
  value: T
  onChange: (next: T) => void
  compact?: boolean
  className?: string
}) {
  return (
    <div className={`obs-seg${compact ? ' obs-seg-compact' : ''} obs-seg-spring ${className}`} role="tablist" aria-label={ariaLabel}>
      {items.map(item => {
        const isActive = item.id === value
        return (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={isActive}
            className={isActive ? 'is-active' : ''}
            onClick={() => onChange(item.id)}
          >
            {isActive && (
              <motion.span
                layoutId={layoutId}
                className="obs-seg-pill"
                aria-hidden="true"
                transition={{ type: 'spring', stiffness: 460, damping: 36 }}
              />
            )}
            <span className="obs-seg-lbl">{item.label}</span>
          </button>
        )
      })}
    </div>
  )
}

/**
 * Crisp tabular-nums animated counter for Ch. 01's 596,049,920 parameter reveal.
 */
export function AnimatedCounter({
  target,
  durationMs = 780,
  reducedMotion = false,
}: {
  target: number
  durationMs?: number
  reducedMotion?: boolean
}) {
  const [val, setVal] = useState(reducedMotion ? target : Math.round(target * 0.42))

  useEffect(() => {
    if (reducedMotion) {
      setVal(target)
      return
    }
    const start = performance.now()
    const from = Math.round(target * 0.42)
    let raf = 0
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs)
      const ease = 1 - Math.pow(1 - t, 3)
      setVal(Math.round(from + (target - from) * ease))
      if (t < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [target, durationMs, reducedMotion])

  return <span className="obs-tabular">{val.toLocaleString('en-US')}</span>
}
