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
  // The browser's own bar on phones follows the site, not only the system setting.
  document.querySelectorAll('meta[name="theme-color"]').forEach(m => m.setAttribute('content', theme === 'dark' ? '#0C0D10' : '#F7F5F0'))
  window.dispatchEvent(new Event('themechange'))
}

/** Change theme with one short fade over the whole page, where the browser can do that. */
function switchTheme(theme: Theme) {
  const doc = document as Document & {
    startViewTransition?: (update: () => void) => { ready: Promise<void>; finished: Promise<void> }
  }
  if (!doc.startViewTransition || document.hidden || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    applyTheme(theme)
    return
  }
  const fade = doc.startViewTransition(() => applyTheme(theme))
  // Both reject when a second click cuts the fade short. The theme itself is already applied.
  fade.ready.catch(() => {})
  fade.finished.catch(() => {})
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
    // Always the opposite of what is on screen, even if React has not caught up with a quick second click.
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
    preference = next
    try { window.localStorage.setItem(THEME_KEY, next) } catch { /* Theme still works when storage is unavailable. */ }
    switchTheme(next)
  }
  return { theme, toggleTheme }
}
