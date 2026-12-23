/** Loads the numbers written by scripts/export_film_data.py. Nothing here is hand-typed. */

export interface Guess { id: number; text: string; p: number }
export interface FloorGuess { answerP: number; answerRank: number; top: Guess[] }

export interface FilmJson {
  meta: { model: string; revision: string }
  prompt: { text: string; tokens: Array<{ id: number; text: string }> }
  answer: { id: number; text: string }
  focus: { layer: number; head: number; kvHead: number }
  one: { tensor: string; row: number; col: number; value: number; bits: string; x: number[]; w: number[]; sum: number }
  wall: {
    shape: [number, number]
    tile: { row: number; col: number; size: number }
    overview: { rows: number; cols: number; max: number }
  }
  floors: FloorGuess[]
}

export interface FilmData {
  film: FilmJson
  tile: Float32Array
  overview: { q: Uint8Array; k: Uint8Array; v: Uint8Array; o: Uint8Array }
  outputs: number[]
}

const url = (name: string) => `${import.meta.env.BASE_URL}film/${name}`

async function get(name: string): Promise<Response> {
  const res = await fetch(url(name))
  if (!res.ok) throw new Error(`Could not load film/${name} (${res.status})`)
  return res
}

const bytes = async (name: string) => new Uint8Array(await (await get(name)).arrayBuffer())

/** BF16 is the top half of a float32. */
export function decodeBF16(raw: Uint16Array): Float32Array {
  const wide = new Uint32Array(raw.length)
  for (let i = 0; i < raw.length; i++) wide[i] = raw[i] << 16
  return new Float32Array(wide.buffer)
}

export async function loadFilmData(): Promise<FilmData> {
  const [film, tile, q, k, v, o, out] = await Promise.all([
    get('film.json').then(r => r.json() as Promise<FilmJson>),
    bytes('qproj-tile.bf16'),
    bytes('qproj-overview.u8'),
    bytes('kproj-overview.u8'),
    bytes('vproj-overview.u8'),
    bytes('oproj-overview.u8'),
    get('qproj-out.json').then(r => r.json() as Promise<{ values: number[] }>),
  ])
  return { film, tile: decodeBF16(new Uint16Array(tile.buffer)), overview: { q, k, v, o }, outputs: out.values }
}

/** All 2,097,152 weights of q_proj as one picture (2 MB). Fetched after the first frame. */
export const loadFullWall = () => bytes('qproj-wall.u8')

/** 1234.5678 -> "1,234.568", with a real minus sign. */
export function num(v: number, digits = 3): string {
  return v.toFixed(digits).replace('-', '\u2212')
}

export function showToken(text: string): string {
  const t = text.trim()
  return t || '(a space)'
}
