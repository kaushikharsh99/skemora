import { describe, expect, it } from 'vitest'
import { decodeBF16, type FilmJson } from './filmData'
import { STORY_SCREENS, STRETCHES, momentAt, restAt } from './filmScroll'
import { BEATS, CAMERA, CELL_POS, FILM_END, FLOORS, TARGET, shotAt, stateAt } from './filmScript'

// The app has no Node types, so load the module by a name TypeScript does not resolve.
const nodeFs = 'node:fs'
const { readFileSync } = (await import(/* @vite-ignore */ nodeFs)) as { readFileSync(path: string): Uint8Array }
const file = (name: string) => readFileSync(`public/film/${name}`)
const text = (name: string) => new TextDecoder().decode(file(name))
const film = JSON.parse(text('film.json')) as FilmJson

describe('film timeline', () => {
  it('has no gaps between beats or camera keys', () => {
    BEATS.slice(1).forEach((b, i) => expect(b.start).toBe(BEATS[i].end))
    CAMERA.slice(1).forEach((k, i) => expect(k.t).toBeGreaterThan(CAMERA[i].t))
  })

  it('never jumps: the camera and every value move smoothly', () => {
    const dt = 1 / 60
    let shot = shotAt(0)
    let state = stateAt(0)
    for (let t = dt; t <= FILM_END; t += dt) {
      const next = shotAt(t)
      expect(Math.abs(Math.log(next.h / shot.h)), `zoom at ${t.toFixed(2)}`).toBeLessThan(0.12)
      for (const axis of ['x', 'y', 'z'] as const) {
        expect(Math.abs(next[axis] - shot[axis]) / Math.max(next.h, next.w), `${axis} at ${t.toFixed(2)}`).toBeLessThan(0.05)
      }
      const now = stateAt(t)
      for (const key of Object.keys(now) as Array<keyof typeof now>) {
        if (key === 'level') continue
        expect(Math.abs(now[key] - state[key]), `${key} at ${t.toFixed(2)}`).toBeLessThan(0.15)
      }
      shot = next
      state = now
    }
  })

  it('keeps the chosen dial in the picture during the whole dive', () => {
    for (let t = 13.4; t <= 24; t += 0.05) {
      const s = shotAt(t)
      expect(Math.abs(s.x - CELL_POS.x)).toBeLessThan(s.h * 0.5)
      expect(Math.abs(s.y - CELL_POS.y)).toBeLessThan(s.h * 0.5)
    }
  })
})

describe('scroll drives the film', () => {
  it('only moves forward as the page scrolls down, and covers the whole film', () => {
    let time = 0
    for (let u = 0; u <= STORY_SCREENS; u += 0.005) {
      const m = momentAt(u)
      expect(m.time).toBeGreaterThanOrEqual(time - 1e-9)
      expect(m.time - time).toBeLessThan(0.12)
      time = m.time
    }
    expect(momentAt(STORY_SCREENS).time).toBeCloseTo(FILM_END, 6)
  })

  it('rests on a still frame with the words fully shown', () => {
    STRETCHES.forEach((_, i) => {
      const m = momentAt(restAt(i))
      expect(m.beat).toBe(i)
      expect(m.time).toBeCloseTo(BEATS[i].end, 6)
      expect(m.text).toBe(1)
    })
  })
})

describe('film numbers come from the export', () => {
  it('zooms into the same weight it later multiplies', () => {
    const { one, wall } = film
    expect([one.row, one.col]).toEqual([TARGET.row, TARGET.col])
    const raw = new Uint8Array(file('qproj-tile.bf16'))
    const tile = decodeBF16(new Uint16Array(raw.buffer, 0, raw.length / 2))
    expect(tile[(one.row - wall.tile.row) * wall.tile.size + (one.col - wall.tile.col)]).toBe(one.value)
    expect(decodeBF16(new Uint16Array([parseInt(one.bits, 2)]))[0]).toBe(one.value)
  })

  it('adds 1,024 products to the value on screen', () => {
    const { one } = film
    const total = one.x.reduce((sum, x, i) => sum + x * one.w[i], 0)
    expect(one.x).toHaveLength(1024)
    expect(total.toFixed(3)).toBe(one.sum.toFixed(3))
    const outputs = JSON.parse(text('qproj-out.json')).values as number[]
    expect(outputs[one.row]).toBeCloseTo(one.sum, 2)
  })

  it('backs up the written claims', () => {
    expect(film.floors).toHaveLength(FLOORS)
    expect(film.floors.findIndex(f => f.answerRank === 1) + 1).toBe(23)
    expect(film.floors.slice(22).every(f => f.answerRank === 1)).toBe(true)
    // Row-times-input sums for the 5 tokens on 28 floors, plus one score per word in the list.
    const rowsPerFloor = 2048 + 1024 + 1024 + 1024 + 3072 + 3072 + 1024
    const sums = rowsPerFloor * FLOORS * film.prompt.tokens.length + 151_936
    expect(sums).toBeGreaterThan(1_800_000)
    expect(sums).toBeLessThan(2_000_000)
  })
})
