/** Colours of the 3D film. The roles stay the same in both themes: blue is stored, cyan is temporary, amber is the followed word. */
export interface FilmPalette {
  light: boolean
  /** Must match --film-bg in film.css, so the canvas has no visible edge. */
  bg: string
  ink: string
  muted: string
  blue: string
  deepBlue: string
  cyan: string
  deepCyan: string
  /** Amber for figures, and a brighter one for filled shapes and the spark. */
  amber: string
  amberFill: string
  /** An empty cell in the number rows. */
  cell: string
  wallLow: string
  wallHigh: string
  wallNegative: string
  card: string
  outputLow: string
}

export const DARK: FilmPalette = {
  light: false,
  bg: '#08090B', ink: '#F0F2F5', muted: '#B8C0CC',
  blue: '#5B9AFF', deepBlue: '#3B6FC4', cyan: '#38D3E8', deepCyan: '#1A7B8C',
  amber: '#F2A93B', amberFill: '#F2A93B', cell: '#15181E',
  wallLow: '#0E172A', wallHigh: '#5B9AFF', wallNegative: '#21458F', card: '#13161C', outputLow: '#1A1208',
}

export const LIGHT: FilmPalette = {
  light: true,
  bg: '#F7F5F0', ink: '#14161A', muted: '#5E6574',
  blue: '#3F7DF0', deepBlue: '#2A5DBE', cyan: '#1AA3BC', deepCyan: '#8CCBD6',
  amber: '#A84A06', amberFill: '#EE9A2B', cell: '#ECE8DF',
  wallLow: '#DFE7F6', wallHigh: '#1D5BD6', wallNegative: '#6F86AE', card: '#FFFFFF', outputLow: '#F6E6CB',
}
