import { useEffect, useState } from 'react'

export type Theme = 'light' | 'dark'
export const THEME_KEY = 'skemora-theme'
const LEGACY_THEME_KEY = 'llmviz-theme'

export function savedTheme(): Theme | null {
  try {
    const primary = window.localStorage.getItem(THEME_KEY)
    if (primary === 'light' || primary === 'dark') return primary
    const legacy = window.localStorage.getItem(LEGACY_THEME_KEY)
    return legacy === 'light' || legacy === 'dark' ? legacy : null
  } catch {
    return null
  }
}

let preference = savedTheme()

export function systemTheme(): Theme {
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

export function applyTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme
  document.documentElement.style.colorScheme = theme
  window.dispatchEvent(new Event('themechange'))
}

export function useTheme() {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
  useEffect(() => {
    const sync = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
    const followSystem = () => { if (!preference) applyTheme(systemTheme()) }
    const storage = (event: StorageEvent) => {
      if (event.key === THEME_KEY || event.key === LEGACY_THEME_KEY || event.key === null) {
        preference = savedTheme()
        applyTheme(preference ?? systemTheme())
      }
    }
    const media = window.matchMedia?.('(prefers-color-scheme: dark)')
    window.addEventListener('themechange', sync)
    window.addEventListener('storage', storage)
    media?.addEventListener('change', followSystem)
    return () => {
      window.removeEventListener('themechange', sync)
      window.removeEventListener('storage', storage)
      media?.removeEventListener('change', followSystem)
    }
  }, [])
  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    preference = next
    try { window.localStorage.setItem(THEME_KEY, next) } catch { /* Theme still works when storage is unavailable. */ }
    applyTheme(next)
  }
  return { theme, toggleTheme }
}
