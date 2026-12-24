import { useCallback, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import Lenis from 'lenis'
import { loadFilmData, num, showToken, type FilmData } from './filmData'
import { BEATS, CHAPTERS, LEVELS, clamp01, levelReached, stateAt } from './filmScript'
import { HERO_SCREENS, STORY_SCREENS, STRETCHES, momentAt, restAt } from './filmScroll'
import type { FilmStage, StageMark } from './FilmStage'
import '../../styles/film.css'

const UNIQUE_WEIGHTS = 596_049_920
const LAUNCH_ID = 'act-launch'

/** Names for parts of the picture. Sizes are the real shapes in the file. */
const MARKS: Record<string, { name: string; note: string }> = {
  table: { name: 'Word table', note: '151,936 pieces of words' },
  floors: { name: '28 floors', note: 'same steps, new numbers' },
  scores: { name: 'Next-word scores', note: 'the word table, used again' },
  query: { name: 'Query', note: '2,048 \u00d7 1,024' },
  key: { name: 'Key', note: '1,024 \u00d7 1,024' },
  value: { name: 'Value', note: '1,024 \u00d7 1,024' },
  combine: { name: 'Combine', note: '1,024 \u00d7 2,048' },
}

const isLight = () => document.documentElement.dataset.theme !== 'dark'

const plain = (headline: string) => headline.replace(/\*/g, '')

function Headline({ text }: { text: string }) {
  return <>{text.split('*').map((part, i) => (i % 2 ? <em key={i}>{part}</em> : part))}</>
}

function LiveLines({ id, t, data }: { id: string; t: number; data: FilmData }) {
  const { one, floors, answer } = data.film
  const s = stateAt(t)
  if (id === 'multiply') {
    const { col, value } = one
    return (
      <>
        <p className="film-sum">
          <span className="is-act">{num(one.x[col], 2)}</span> × <span className="is-weight">{num(value)}</span> = {num(one.x[col] * value)}
        </p>
        <p>And 1,023 more pairs, all at the same moment.</p>
      </>
    )
  }
  if (id === 'add') {
    // The same landing order as the bars on stage, so the total is the true running sum.
    const landed = Math.min(1024, Math.max(0, Math.floor(((s.pour * 1.32 - 0.52) / 0.8) * 1024) + 1))
    let total = 0
    for (let i = 0; i < landed; i++) total += one.x[i] * one.w[i]
    return (
      <>
        <p className="film-sum is-big">{num(landed >= 1024 ? one.sum : total)}</p>
        <p>{landed >= 1024 ? 'This is a real value from the model\u2019s run.' : `${landed.toLocaleString('en-US')} of 1,024 added`}</p>
      </>
    )
  }
  if (id === 'fall' || id === 'lead') {
    const floor = Math.floor(s.floor + 1e-4)
    if (floor < 1) return <p>We stop the spark on each floor and ask for its best guess.</p>
    const g = floors[floor - 1]
    return (
      <div className="film-board">
        <p>Floor <b>{floor}</b> of {floors.length}</p>
        <ol>
          {g.top.map(item => (
            <li key={item.id} className={item.id === answer.id ? 'is-answer' : ''}>
              <span>{showToken(item.text)}</span>
              <i><u style={{ width: `${Math.max(1, item.p * 100)}%` }} /></i>
              <b>{item.p < 0.005 ? '<1' : Math.round(item.p * 100)}%</b>
            </li>
          ))}
        </ol>
        <p>{`\u201c${answer.text.trim()}\u201d is number ${g.answerRank.toLocaleString('en-US')} on the list.`}</p>
      </div>
    )
  }
  return null
}

/**
 * The scroll-driven opening of the homepage. `children` is the hero text, shown over
 * the standing model before the story starts.
 */
export default function FilmStory({ children }: { children: ReactNode }) {
  const trackRef = useRef<HTMLElement>(null)
  const stickyRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const stage = useRef<FilmStage | null>(null)
  const lenis = useRef<Lenis | null>(null)
  const position = useRef(0)
  const snap = useRef(true)
  const kick = useRef<() => void>(() => {})
  const heading = useRef<number | null>(null)
  const [u, setU] = useState(0)
  const [marks, setMarks] = useState<StageMark[]>([])
  const [data, setData] = useState<FilmData | null>(null)
  const [error, setError] = useState('')
  const [reduced, setReduced] = useState(false)
  const [launched, setLaunched] = useState(false)
  const reducedRef = useRef(false)

  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    if (!mq) return
    const apply = () => {
      reducedRef.current = mq.matches
      setReduced(mq.matches)
      kick.current()
    }
    apply()
    mq.addEventListener?.('change', apply)
    return () => mq.removeEventListener?.('change', apply)
  }, [])

  // With reduced motion the film is a set of still pictures: every beat shows its last frame.
  const frameAt = useCallback((at: number) => {
    const m = momentAt(at)
    if (!reducedRef.current) return m
    return { ...m, time: m.beat < 0 ? 0 : BEATS[m.beat].end, text: m.beat < 0 ? 0 : 1 }
  }, [])

  /** Scroll position in pixels for a story position in screens. */
  const pixelsFor = useCallback((screens: number) => {
    const track = trackRef.current
    const sticky = stickyRef.current
    if (!track || !sticky) return 0
    const top = track.getBoundingClientRect().top + window.scrollY - (parseFloat(getComputedStyle(sticky).top) || 0)
    return top + (screens / STORY_SCREENS) * (track.offsetHeight - sticky.offsetHeight)
  }, [])

  useEffect(() => {
    let frame = 0
    let last = 0
    const read = () => {
      const start = pixelsFor(0)
      const span = pixelsFor(STORY_SCREENS) - start
      return span > 0 ? Math.min(STORY_SCREENS, Math.max(0, ((window.scrollY - start) / span) * STORY_SCREENS)) : 0
    }
    const tick = (now: number) => {
      const dt = Math.min(0.05, last ? (now - last) / 1000 : 0.016)
      last = now
      const target = read()
      const gap = target - position.current
      if (snap.current || reducedRef.current || Math.abs(gap) < 0.0004) position.current = target
      else position.current += gap * (1 - Math.exp(-dt * 14))
      snap.current = false
      stage.current?.render(frameAt(position.current).time)
      setU(position.current)
      if (stage.current) setMarks(stage.current.marks)
      setLaunched(window.scrollY > pixelsFor(STORY_SCREENS) + window.innerHeight * 0.6)
      if (position.current !== target) frame = requestAnimationFrame(tick)
      else { frame = 0; last = 0 }
    }
    kick.current = () => { if (!frame) frame = requestAnimationFrame(tick) }
    const onScroll = () => kick.current()
    // A new window size changes the length of the page, so return to the same moment of the film.
    let length = trackRef.current?.offsetHeight ?? 0
    const onResize = () => {
      const now = trackRef.current?.offsetHeight ?? 0
      const inside = position.current > 0 && position.current < STORY_SCREENS
      if (now !== length && inside) {
        snap.current = true
        lenis.current?.resize()
        const y = pixelsFor(position.current)
        if (lenis.current) lenis.current.scrollTo(y, { immediate: true, force: true })
        else window.scrollTo(0, y)
      }
      length = now
      kick.current()
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onResize)
    kick.current()
    return () => {
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onResize)
      cancelAnimationFrame(frame)
      kick.current = () => {}
    }
  }, [frameAt, pixelsFor])

  useEffect(() => {
    const host = stageRef.current
    if (!host) return
    let alive = true
    let observer: ResizeObserver | null = null
    Promise.all([loadFilmData(), import('./FilmStage'), document.fonts?.load('500 100px "IBM Plex Mono"')])
      .then(([loaded, mod]) => {
        if (!alive) return
        stage.current = new mod.FilmStage(host, loaded, isLight())
        observer = new ResizeObserver(() => {
          stage.current?.resize()
          kick.current()
        })
        observer.observe(host)
        setData(loaded)
        kick.current()
      })
      .catch(() => {
        if (alive) setError('The 3D view could not start in this browser. You can still explore any model.')
      })
    const onTheme = () => {
      stage.current?.setLight(isLight())
      kick.current()
    }
    window.addEventListener('themechange', onTheme)
    return () => {
      alive = false
      window.removeEventListener('themechange', onTheme)
      observer?.disconnect()
      stage.current?.dispose()
      stage.current = null
    }
  }, [])

  // Smooth wheel scrolling. Touch and keyboard scrolling stay native.
  useEffect(() => {
    if (reduced) return
    let frame = 0
    let smooth: Lenis
    try {
      smooth = new Lenis({ lerp: 0.12, smoothWheel: true })
    } catch {
      return
    }
    lenis.current = smooth
    const loop = (now: number) => {
      smooth.raf(now)
      frame = requestAnimationFrame(loop)
    }
    frame = requestAnimationFrame(loop)
    return () => {
      cancelAnimationFrame(frame)
      smooth.destroy()
      lenis.current = null
    }
  }, [reduced])

  const jump = useCallback((y: number) => {
    snap.current = true
    if (lenis.current) lenis.current.scrollTo(y, { immediate: true, force: true })
    else window.scrollTo(0, y)
    kick.current()
  }, [])

  /** Play to the still frame of a beat at the film's own speed. Repeated presses hurry it along. */
  const playTo = useCallback((index: number) => {
    const i = Math.max(-1, Math.min(BEATS.length - 1, index))
    const y = pixelsFor(restAt(i))
    if (!lenis.current) { jump(y); return }
    const hurry = heading.current !== null
    heading.current = i
    const beat = BEATS[Math.max(0, i)]
    const forward = y > window.scrollY
    const seconds = hurry ? 1.4 : (beat.end - beat.start + 0.3) * (forward ? 1 : 0.6)
    lenis.current.scrollTo(y, { duration: seconds, easing: x => x, onComplete: () => { heading.current = null } })
  }, [jump, pixelsFor])

  // A wheel or touch takes over from a playing beat.
  useEffect(() => {
    const free = () => { heading.current = null }
    window.addEventListener('wheel', free, { passive: true })
    window.addEventListener('touchstart', free, { passive: true })
    return () => {
      window.removeEventListener('wheel', free)
      window.removeEventListener('touchstart', free)
    }
  }, [])

  const current = useCallback(() => {
    if (heading.current !== null) return heading.current
    let i = -1
    while (i < BEATS.length - 1 && restAt(i + 1) <= position.current + 0.01) i++
    return i
  }, [])

  const toLaunch = useCallback(() => {
    const el = document.getElementById(LAUNCH_ID)
    if (el) jump(el.getBoundingClientRect().top + window.scrollY - 56)
  }, [jump])

  /** 1 to 3 are the film's chapters, 4 is the explorer. The jump event also takes 0: play from the top. */
  const toChapter = useCallback((n: number) => {
    if (n > CHAPTERS.length) { toLaunch(); return }
    const first = BEATS.findIndex(b => b.slide === CHAPTERS[Math.max(0, n - 1)].slide)
    jump(pixelsFor(restAt(first)))
  }, [jump, pixelsFor, toLaunch])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft')) return
      const target = e.target as HTMLElement | null
      if (target?.closest?.('input, textarea, select, [role="dialog"], [role="tablist"], [contenteditable]')) return
      const sticky = stickyRef.current
      if (!sticky || sticky.getBoundingClientRect().bottom < window.innerHeight * 0.4) return
      const step = e.key === 'ArrowRight' ? 1 : -1
      const from = current()
      if (step > 0 && from >= BEATS.length - 1) return
      e.preventDefault()
      const between = heading.current === null && from >= 0 && position.current > restAt(from) + 0.05
      playTo(step < 0 && between ? from : from + step)
    }
    const onJump = (e: Event) => {
      const n = (e as CustomEvent<number>).detail
      if (n === 0) playTo(0)
      else if (typeof n === 'number') toChapter(n)
    }
    window.addEventListener('keydown', onKey)
    window.addEventListener('skemora:jump-act', onJump)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('skemora:jump-act', onJump)
    }
  }, [current, playTo, toChapter])

  // Open links such as #ch=02 on that chapter.
  useEffect(() => {
    const n = Number(/^#ch=0?([1-9])$/.exec(window.location.hash)?.[1] ?? 0)
    if (!n) return
    const timer = window.setTimeout(() => toChapter(n), 60)
    return () => window.clearTimeout(timer)
  }, [toChapter])

  const { beat: index, time: t, text, hero } = frameAt(u)
  const beat = BEATS[Math.max(0, index)]
  const chapter = launched ? CHAPTERS.length + 1 : index < 0 ? 0 : CHAPTERS.findIndex(c => c.slide === beat.slide) + 1

  const started = useRef(false)
  useEffect(() => {
    // Leave the address alone until the reader has moved, so an opening link is not wiped.
    if (chapter > 0) started.current = true
    if (!started.current) return
    const hash = chapter > 0 ? `#ch=0${chapter}` : ''
    if (hash !== window.location.hash) {
      window.history.replaceState(window.history.state, '', `${window.location.pathname}${window.location.search}${hash}`)
    }
  }, [chapter])

  const s = stateAt(t)
  const leadFloor = (data?.film.floors.findIndex(f => f.answerRank === 1) ?? -1) + 1
  const leading = leadFloor > 0 && s.floor + 1e-4 >= leadFloor
  const headline =
    beat.id === 'pull' ? Math.round(UNIQUE_WEIGHTS * s.counter).toLocaleString('en-US')
    : beat.id === 'lead' && data && leading ? `\u201c${data.film.answer.text.trim()}\u201d takes the lead *on floor ${leadFloor}.*`
    : beat.headline
  const chrome = clamp01((u - HERO_SCREENS * 0.6) / 0.15)

  return (
    <section
      ref={trackRef}
      className="film"
      style={{ '--film-screens': STORY_SCREENS } as CSSProperties}
      aria-label="What is inside an AI model"
    >
      <div ref={stickyRef} className="film-sticky">
        <div ref={stageRef} className={`film-stage${data ? ' is-ready' : ''}`} onClick={() => { if (index < BEATS.length - 1) playTo(current() + 1) }}>
          <div className="film-marks" aria-hidden="true">
            {marks.map(m => m.show > 0.01 && (
              <div key={m.id} className={`film-mark is-${m.id}`} style={{ opacity: m.show, transform: `translate(${m.x.toFixed(1)}px, ${m.y.toFixed(1)}px)` }}>
                <span><strong>{MARKS[m.id].name}</strong><small>{MARKS[m.id].note}</small></span>
              </div>
            ))}
          </div>
          {error && <p className="film-wait">{error}</p>}
        </div>

        <div className="film-hero" style={{ opacity: hero, visibility: hero > 0 ? 'visible' : 'hidden', transform: `translateY(${(hero - 1) * 24}px)` }}>
          {children}
        </div>

        {index >= 0 && (
          <div className="film-text">
            <div key={beat.id} style={{ opacity: text }}>
              <h2 className={beat.id === 'pull' ? 'is-number' : ''}><Headline text={headline} /></h2>
              {beat.lines.map(line => <p key={line}>{line}</p>)}
              {data && <LiveLines id={beat.id} t={t} data={data} />}
              {beat.tag && <small className="film-tag">{beat.tag}</small>}
              {beat.next && <button type="button" className="film-next" onClick={() => playTo(index + 1)}>{beat.next}</button>}
            </div>
          </div>
        )}
        <span className="film-status" role="status">
          {index >= 0 ? `${plain(beat.headline)} ${beat.lines.join(' ')}` : ''}
        </span>

        <ol className="film-gauge" aria-label="Depth" style={{ opacity: chrome }}>
          {LEVELS.map((name, i) => (
            <li key={name} aria-current={s.level === i ? 'true' : undefined}>
              <span>{levelReached(i, t) ? name : ''}</span>
            </li>
          ))}
        </ol>

        <nav className="film-foot" aria-label="Story chapters" style={{ opacity: chrome, visibility: chrome > 0 ? 'visible' : 'hidden' }}>
          {CHAPTERS.map((c, n) => {
            const own = BEATS.map((b, i) => (b.slide === c.slide ? i : -1)).filter(i => i >= 0)
            const from = STRETCHES[own[0]].from
            const end = STRETCHES[own[own.length - 1]]
            return (
              <button key={c.slide} type="button" aria-current={chapter === n + 1 ? 'step' : undefined} onClick={() => toChapter(n + 1)}>
                <span data-short={c.short}>{c.label}</span>
                <i><b style={{ transform: `scaleX(${clamp01((u - from) / (end.from + end.move - from))})` }} /></i>
              </button>
            )
          })}
          <button type="button" className="film-skip" onClick={toLaunch}>Skip to explorer</button>
        </nav>
      </div>
    </section>
  )
}
