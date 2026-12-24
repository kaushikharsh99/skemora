/**
 * Maps scroll to film time. Position is counted in "screens" of scrolling, so the
 * pace is the same on every display. Pure functions: scrolling up is exact reverse.
 */
import { BEATS, clamp01 } from './filmScript'

/** Screens of scrolling before the first beat, while the opening text leaves. */
export const HERO_SCREENS = 0.5
/** After each beat the picture stands still for this long, so the text can be read. */
const HOLD = 0.34

export interface Stretch { from: number; move: number; hold: number }

let at = HERO_SCREENS
export const STRETCHES: Stretch[] = BEATS.map((b, i) => {
  const s = { from: at, move: Math.max(0.42, (b.end - b.start) * 0.105), hold: i === BEATS.length - 1 ? 0.2 : HOLD }
  at += s.move + s.hold
  return s
})
export const STORY_SCREENS = at

/** The scroll position where beat `i` stands still. -1 is the opening. */
export const restAt = (i: number) => (i < 0 ? 0 : STRETCHES[i].from + STRETCHES[i].move + STRETCHES[i].hold * 0.3)

export interface StoryMoment { beat: number; time: number; text: number; hero: number }

export function momentAt(u: number): StoryMoment {
  const hero = 1 - clamp01((u - 0.06) / 0.3)
  if (u < HERO_SCREENS) return { beat: -1, time: 0, text: 0, hero }
  let i = STRETCHES.length - 1
  while (i > 0 && STRETCHES[i].from > u) i--
  const { from, move, hold } = STRETCHES[i]
  const beat = BEATS[i]
  const time = beat.start + (beat.end - beat.start) * clamp01((u - from) / move)
  const fadeIn = clamp01((u - from) / 0.1)
  const fadeOut = i === STRETCHES.length - 1 ? 1 : clamp01((from + move + hold - u) / 0.08)
  return { beat: i, time, text: Math.min(fadeIn, fadeOut), hero: 0 }
}
