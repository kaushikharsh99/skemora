/**
 * The film as pure functions of one number: film time in seconds.
 * Nothing here may read a clock or a random source, so playing backwards is exact.
 */

export interface Beat {
  id: string
  slide: 18 | 19 | 24
  start: number
  end: number
  /** Words between asterisks are set in the serif italic. */
  headline: string
  lines: string[]
  tag?: string
  next?: string
}

const LENGTHS: Array<Omit<Beat, 'start' | 'end'> & { length: number }> = [
  { id: 'tower', slide: 18, length: 3.5, headline: 'This is the *whole model.*', lines: ['The small amber light is the word \u201cis\u201d, waiting on the first floor.'], next: 'Go inside' },
  { id: 'open', slide: 18, length: 6.5, headline: 'One floor. *One block.*', lines: ['A floor is called a layer.', 'This block inside it is called attention.'] },
  { id: 'matrix', slide: 18, length: 7, headline: 'One grid *of numbers.*', lines: ['2,048 rows by 1,024 columns.', 'Up close, the pattern turns into tiles.'] },
  { id: 'one', slide: 18, length: 7, headline: 'One *dial.*', lines: ['Row 267, column 27.', 'It was learned before you arrived. It never moves.'] },
  { id: 'bits', slide: 18, length: 5, headline: 'Sixteen *bits.*', lines: ['1 for the sign, 8 for the size, 7 for the detail.', 'There is nothing below this.'], next: 'Pull back' },
  { id: 'pull', slide: 18, length: 3.5, headline: '596,049,920', lines: ['dials like that one.'] },
  { id: 'pairs', slide: 19, length: 6, headline: 'Your word meets *one row.*', lines: ['The word \u201cis\u201d is now 1,024 numbers.', 'Each one lines up with one dial.'] },
  { id: 'multiply', slide: 19, length: 5, headline: 'Every pair *multiplies.*', lines: [] },
  { id: 'add', slide: 19, length: 6.5, headline: 'Then it all *adds up.*', lines: [] },
  { id: 'fire', slide: 19, length: 5, headline: 'You just watched one of *nearly two million.*', lines: ['That is the work behind one guessed word.', 'This grid alone does 2,048 of them at once.'] },
  { id: 'stack', slide: 24, length: 5, headline: 'One floor *becomes 28.*', lines: ['The same steps on every floor.', 'Different numbers each time.'] },
  { id: 'fall', slide: 24, length: 10.5, headline: 'What if it *stopped here?*', lines: [], tag: 'our peek: the model does not do this itself' },
  { id: 'lead', slide: 24, length: 8, headline: 'Something *is climbing.*', lines: [], tag: 'our peek: the model does not do this itself' },
]

let clock = 0
export const BEATS: Beat[] = LENGTHS.map(({ length, ...beat }) => {
  const start = clock
  clock += length
  return { ...beat, start, end: clock }
})
export const FILM_END = clock

export const CHAPTERS = [
  { slide: 18, label: 'The Deep Zoom', short: 'Zoom' },
  { slide: 19, label: 'One real number', short: 'Number' },
  { slide: 24, label: '28 floors', short: 'Floors' },
] as const

export function beatIndexAt(t: number): number {
  const i = BEATS.findIndex(b => t <= b.end + 1e-6)
  return i < 0 ? BEATS.length - 1 : i
}

export const clamp01 = (x: number) => Math.min(1, Math.max(0, x))
export const mix = (a: number, b: number, k: number) => a + (b - a) * k
const smoother = (x: number) => x * x * x * (x * (x * 6 - 15) + 10)

/** Eased keyframes: [time, value] pairs in time order. */
export function track(t: number, keys: ReadonlyArray<readonly [number, number]>): number {
  if (t <= keys[0][0]) return keys[0][1]
  for (let i = 1; i < keys.length; i++) {
    if (t <= keys[i][0]) {
      const [t0, a] = keys[i - 1]
      const [t1, b] = keys[i]
      return mix(a, b, smoother((t - t0) / (t1 - t0)))
    }
  }
  return keys[keys.length - 1][1]
}

/* ---------- World ---------- */

export const FLOORS = 28
export const PITCH = 9
export const floorY = (i: number) => 118 - PITCH * i
export const SLIDE_OUT = 120
/** One weight. The Query wall is 1,024 cells wide and 46 units across. */
export const CELL = 46 / 1024
export const ATTN = { x: -34, y: floorY(0), z: SLIDE_OUT }
export const TARGET = { row: 267, col: 27 }
export const CELL_POS = {
  x: ATTN.x - 23 + (TARGET.col + 0.5) * CELL,
  y: ATTN.y + 46 - (TARGET.row + 0.5) * CELL,
  z: ATTN.z,
}
export const SUM_POS = { x: ATTN.x, y: CELL_POS.y - 17, z: ATTN.z + 8 }

export interface FilmState {
  power: number
  others: number
  floorOut: number
  bloom: number
  flip: number
  solo: number
  exact: number
  bits: number
  rowFocus: number
  rig: number
  arrive: number
  grow: number
  ripple: number
  pour: number
  sum: number
  sumHome: number
  fire: number
  outputs: number
  cascade: number
  floor: number
  spark: number
  pulse: number
  counter: number
  level: number
}

const steps = (t: number, keys: ReadonlyArray<readonly [number, number]>) =>
  keys.reduce((v, [at, value]) => (t >= at ? value : v), keys[0][1])

export const LEVELS = ['Model', 'Layer', 'Block', 'Matrix', 'Number', 'Bits'] as const
const LEVEL_KEYS = [
  [0, 0], [5, 1], [8, 2], [11.5, 3], [19, 4], [25.5, 5],
  [29.4, 4], [29.8, 3], [30.5, 2], [31.2, 1], [31.8, 0], [33.4, 1], [34.2, 2], [35, 3], [37.2, 4], [41.5, 3], [56, 2], [56.8, 1], [57.6, 0],
] as const
export const levelReached = (level: number, t: number) => t >= (LEVEL_KEYS.find(k => k[1] === level)?.[0] ?? 0)

export function stateAt(t: number): FilmState {
  return {
    power: track(t, [[0, 0.8], [2.6, 1]]),
    others: track(t, [[4, 1], [6.2, 0.3], [9.5, 0.12], [30.6, 0.12], [32, 1], [32.8, 1], [34.6, 0.12], [56, 0.12], [57.4, 0.2]]),
    floorOut: track(t, [[3.7, 0], [6, 1], [31.1, 1], [32.1, 0], [32.7, 0], [34, 1], [56.2, 1], [57.6, 0]]),
    bloom: track(t, [[6.4, 0], [9.6, 1], [30.3, 1], [31.5, 0], [33.4, 0], [35, 1], [55.1, 1], [56.8, 0]]),
    flip: track(t, [[17.6, 0], [21, 1], [29.2, 1], [30, 0]]),
    solo: track(t, [[21, 0], [23, 1], [29, 1], [29.6, 0]]),
    exact: track(t, [[22.2, 0], [23.4, 1], [29, 1], [29.4, 0]]),
    bits: track(t, [[24.3, 0], [27, 1], [29, 1], [29.5, 0]]),
    rowFocus: track(t, [[35.2, 0], [36.4, 1], [50.2, 1], [51.2, 0]]),
    rig: track(t, [[35.2, 0], [35.9, 1], [50, 1], [50.9, 0]]),
    arrive: track(t, [[35.3, 0], [37, 1]]),
    grow: track(t, [[36.4, 1], [38, 0], [40.4, 0], [43, 1]]),
    ripple: track(t, [[38.9, 0], [40.2, 0.18], [43.2, 1]]),
    pour: clamp01((t - 44) / 4.4),
    sum: track(t, [[47.9, 0], [49, 1], [55, 1], [55.5, 0]]),
    sumHome: track(t, [[50.3, 0], [51.9, 1]]),
    fire: track(t, [[50.8, 0], [54.3, 1], [55, 1], [55.6, 0]]),
    outputs: track(t, [[50.8, 0], [51.4, 1], [55, 1], [55.6, 0]]),
    cascade: track(t, [[57.2, 0], [59.6, 1]]),
    floor: fallAt(t),
    spark: track(t, [[0.8, 0], [2.4, 1], [10, 1], [12.4, 0], [30.6, 0], [31.6, 1], [33.4, 1], [35, 0], [57, 0], [58, 1]]),
    pulse: track(t, [[31.6, 0], [32.1, 1], [32.5, 0]]),
    counter: track(t, [[29.1, 0], [32, 1]]),
    level: steps(t, LEVEL_KEYS),
  }
}

/** Which floor the spark has finished. 0 is above floor 1, 28 is out of the tower. */
export function fallAt(t: number): number {
  if (t <= 60.4) return 0
  if (t <= 70.2) return 20 * clamp01((t - 60.4) / 9.8)
  return track(t, [[70.5, 20], [71.7, 21], [73.3, 22], [75.6, 23], [76, 23], [77.8, 28]])
}

/* ---------- Camera ---------- */

export interface CameraKey {
  t: number
  x: number; y: number; z: number
  /** Degrees around and above the subject. */
  az: number; el: number
  /** Size of the area that must fit in the picture, in world units. */
  w: number; h: number
}

const TOWER = { x: -56, y: 0, z: 0, w: 235, h: 385 }
const C = CELL
const BLOOM = { x: ATTN.x + 20, y: ATTN.y, z: ATTN.z }
export const CAMERA: CameraKey[] = [
  { t: 0, ...TOWER, az: -29, el: 13, w: 250, h: 410 },
  { t: 3.5, ...TOWER, az: -25, el: 11 },
  { t: 6.3, x: -56, y: ATTN.y - 6, z: ATTN.z * 0.8, az: -26, el: 22, w: 190, h: 110 },
  { t: 10, ...BLOOM, az: -14, el: 7, w: 222, h: 128 },
  { t: 13.4, ...ATTN, az: 0, el: 0, w: 54, h: 100 },
  { t: 17, ...CELL_POS, az: 0, el: 0, w: 22 * C, h: 22 * C },
  { t: 20.6, ...CELL_POS, az: 0, el: 0, w: 6.4 * C, h: 6.4 * C },
  { t: 23.4, ...CELL_POS, az: 0, el: 0, w: 1.5 * C, h: 1.5 * C },
  { t: 24, ...CELL_POS, az: 0, el: 0, w: 1.5 * C, h: 1.5 * C },
  { t: 26.8, ...CELL_POS, y: CELL_POS.y - 0.42 * C, az: 0, el: 0, w: 3.5 * C, h: 2.2 * C },
  { t: 29, ...CELL_POS, y: CELL_POS.y - 0.42 * C, az: 0, el: 0, w: 3.5 * C, h: 2.2 * C },
  { t: 32.2, ...TOWER, az: -25, el: 11 },
  { t: 32.6, ...TOWER, az: -25, el: 11 },
  { t: 35.4, ...ATTN, az: -8, el: 4, w: 58, h: 104 },
  { t: 38.3, ...CELL_POS, az: 0, el: 0, w: 9.4 * C, h: 5.6 * C },
  { t: 40.1, ...CELL_POS, az: 0, el: 0, w: 9.4 * C, h: 5.6 * C },
  { t: 43.3, x: ATTN.x, y: CELL_POS.y - 7, z: ATTN.z + 8, az: -12, el: 5, w: 51, h: 30 },
  { t: 50, x: ATTN.x, y: CELL_POS.y - 7, z: ATTN.z + 8, az: -6, el: 3, w: 50, h: 29 },
  { t: 53.6, x: ATTN.x + 7, y: ATTN.y, z: ATTN.z, az: -10, el: 4, w: 74, h: 106 },
  { t: 55, x: ATTN.x + 7, y: ATTN.y, z: ATTN.z, az: -10, el: 4, w: 74, h: 106 },
  { t: 59.4, ...TOWER, az: -30, el: 8 },
  { t: 60.2, ...TOWER, az: -30, el: 8 },
]

export interface Shot { x: number; y: number; z: number; az: number; el: number; w: number; h: number }

const logMix = (a: number, b: number, k: number) => Math.exp(mix(Math.log(a), Math.log(b), k))

export function shotAt(t: number): Shot {
  const last = CAMERA[CAMERA.length - 1]
  if (t >= last.t) {
    // Follow the spark down the tower, half a floor behind, then step back at the end.
    const near = track(t, [[60.2, 0], [62.4, 1], [76.2, 1], [78.2, 0]])
    return {
      x: last.x, z: last.z,
      y: mix(last.y, floorY(Math.max(0, fallAt(t) - 1.5)), near),
      az: mix(last.az, -24, near), el: mix(last.el, 14, near),
      w: logMix(last.w, 200, near), h: logMix(last.h, 128, near),
    }
  }
  let i = 1
  while (CAMERA[i].t < t) i++
  const a = CAMERA[i - 1]
  const b = CAMERA[i]
  const k = smoother(clamp01((t - a.t) / Math.max(1e-6, b.t - a.t)))
  const h = logMix(a.h, b.h, k)
  const w = logMix(a.w, b.w, k)
  // Zoom to a point: while the picture shrinks 4,000 times, the subject must stay in it.
  const ratio = Math.abs(Math.log(b.h / a.h))
  const m = ratio > 0.7 ? (h - a.h) / (b.h - a.h) : k
  return {
    x: mix(a.x, b.x, m), y: mix(a.y, b.y, m), z: mix(a.z, b.z, m),
    az: mix(a.az, b.az, k), el: mix(a.el, b.el, k), w, h,
  }
}
