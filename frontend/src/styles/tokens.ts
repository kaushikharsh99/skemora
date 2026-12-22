/**
 * Single shared semantic token source of truth for the
 * "Tungsten Optical Observatory" design system.
 *
 * Drives DOM UI, 2D SVG graphs, 3D WebGL shaders/materials,
 * legend dots, badges, and walkthrough text from one module.
 */

export type TensorSemanticRole = 'weight' | 'act' | 'agg' | 'vision' | 'adapter' | 'io'

export interface SemanticColorPair {
  light: string
  dark: string
}

export interface TensorRoleSpec {
  id: TensorSemanticRole
  label: string
  humanName: string
  color: SemanticColorPair
  deep: SemanticColorPair
  tint: SemanticColorPair
  neg: SemanticColorPair
  tag: SemanticColorPair
}

export const OBSERVATORY_SURFACES = {
  surface0: { light: '#F7F5F0', dark: '#0C0D10' },
  surface1: { light: '#FFFFFF', dark: '#13161C' },
  surface2: { light: '#EFECE5', dark: '#1B1F28' },
  surface3: { light: '#E5E0D6', dark: '#242936' },
  borderSubtle: { light: '#DCD7CC', dark: '#2E3442' },
  borderStrong: { light: 'rgba(20, 22, 26, 0.22)', dark: 'rgba(255, 255, 255, 0.18)' },
  borderWarm: { light: 'rgba(180, 83, 9, 0.30)', dark: 'rgba(242, 169, 59, 0.28)' },
  inkDisplay: { light: '#14161A', dark: '#F4EFE6' },
  inkPrimary: { light: '#14161A', dark: '#F0F2F5' },
  inkSecondary: { light: '#434A58', dark: '#D0D7E2' },
  inkMuted: { light: '#5E6574', dark: '#B0BCCC' },
  inkRule: { light: '#7A8190', dark: '#6B7485' },
  accentCta: { light: '#14161A', dark: '#F2A93B' },
  accentCtaInk: { light: '#FFFFFF', dark: '#0C0D10' },
  accentBone: { light: '#FFFFFF', dark: '#F4EFE6' },
  accentBoneInk: { light: '#14161A', dark: '#0C0D10' },
  accentTungsten: { light: '#B45309', dark: '#F2A93B' },
  gridDot: { light: '#CFCAC0', dark: '#262C38' },
} as const

export const TENSOR_ROLES: Record<TensorSemanticRole, TensorRoleSpec> = {
  weight: {
    id: 'weight',
    label: 'Weights (learned)',
    humanName: 'Cobalt Blue',
    color: { light: '#1D5BD6', dark: '#5B9AFF' },
    deep: { light: '#143D91', dark: '#2E5CA8' },
    tint: { light: '#E6EEFC', dark: 'rgba(91, 154, 255, 0.16)' },
    neg: { light: '#0E2457', dark: '#111E36' },
    tag: { light: '#1949AA', dark: '#3569BD' },
  },
  act: {
    id: 'act',
    label: 'Activations (per token)',
    humanName: 'Optical Cyan',
    color: { light: '#0B7285', dark: '#38D3E8' },
    deep: { light: '#074C59', dark: '#1A7B8C' },
    tint: { light: '#E2F3F6', dark: 'rgba(56, 211, 232, 0.15)' },
    neg: { light: '#06323B', dark: '#0D2A30' },
    tag: { light: '#095A69', dark: '#1C8596' },
  },
  agg: {
    id: 'agg',
    label: 'Norm / Gate / Softmax',
    humanName: 'Tungsten Amber',
    color: { light: '#B45309', dark: '#F5A623' },
    deep: { light: '#7A3806', dark: '#A86E10' },
    tint: { light: '#FDF0DE', dark: 'rgba(245, 166, 35, 0.16)' },
    neg: { light: '#4A2104', dark: '#382509' },
    tag: { light: '#92400E', dark: '#B37412' },
  },
  vision: {
    id: 'vision',
    label: 'Vision (patches & ViT)',
    humanName: 'Spectral Violet',
    color: { light: '#6D28D9', dark: '#A78BFA' },
    deep: { light: '#491A94', dark: '#6648B8' },
    tint: { light: '#EFE9FC', dark: 'rgba(167, 139, 250, 0.16)' },
    neg: { light: '#2D105C', dark: '#23183D' },
    tag: { light: '#5B21B6', dark: '#7052BF' },
  },
  adapter: {
    id: 'adapter',
    label: 'Projector / Router',
    humanName: 'Signal Coral',
    color: { light: '#BE123C', dark: '#FB7185' },
    deep: { light: '#830C29', dark: '#B03D50' },
    tint: { light: '#FCE7EC', dark: 'rgba(251, 113, 133, 0.16)' },
    neg: { light: '#4E0718', dark: '#3B151D' },
    tag: { light: '#9F1239', dark: '#BD4256' },
  },
  io: {
    id: 'io',
    label: 'Tokens / IO',
    humanName: 'Titanium Silver',
    color: { light: '#475569', dark: '#B8C0CC' },
    deep: { light: '#2C3644', dark: '#6E7787' },
    tint: { light: '#EBF0F5', dark: 'rgba(184, 192, 204, 0.14)' },
    neg: { light: '#1B222C', dark: '#242933' },
    tag: { light: '#334155', dark: '#707B8C' },
  },
}

/** 3D stage studio lighting & clear-color parameters synced with surfaces */
export const OBSERVATORY_STAGE_PALETTE = {
  light: {
    clearColor: '#F7F5F0',
    domeCenter: '#FAF8F4',
    domeEdge: '#ECE7DC',
    floorLine: '#D3CEC2',
    floorMajor: '#B8B1A2',
    keyLight: '#FFF5E6',
    fillLight: '#DCE6F5',
    rimLight: '#E8A84C',
    caliperInk: '#5E6574',
    silhouette: '#8B92A1',
  },
  dark: {
    clearColor: '#0C0D10',
    domeCenter: '#181D29',
    domeEdge: '#0C0D10',
    floorLine: '#252B38',
    floorMajor: '#384152',
    keyLight: '#FFE4BC',
    fillLight: '#9EC0F2',
    rimLight: '#F2A93B',
    caliperInk: '#B0BCCC',
    silhouette: '#465066',
  },
} as const
