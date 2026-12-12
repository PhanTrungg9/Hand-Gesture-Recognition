import type { Settings } from '../types'

export function cn(...values: Array<string | false | null | undefined>) {
  return values.filter(Boolean).join(' ')
}

export function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

export function percent(value: number) {
  return `${Math.round(clamp(value, 0, 1) * 100)}%`
}

export function formatAccuracy(value?: number | null) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—'
  return `${(value * 100).toFixed(1)}%`
}

export function applyDiacritic(sentence: string[], token: string): string[] {
  const next = [...sentence]
  const lastIndex = next.length - 1
  if (lastIndex >= 0) {
    const last = next[lastIndex].toLowerCase()
    if (token === 'DẤU MŨ') {
      const mapped: Record<string, string> = {
        a: 'â',
        e: 'ê',
        o: 'ô',
      }
      if (mapped[last]) {
        next[lastIndex] = mapped[last]
        return next
      }
    }
    if (token === 'DẤU MÓC') {
      const mapped: Record<string, string> = {
        o: 'ơ',
        u: 'ư',
      }
      if (mapped[last]) {
        next[lastIndex] = mapped[last]
        return next
      }
    }
  }
  next.push(token === 'DẤU MŨ' ? '◌̂' : token === 'DẤU MÓC' ? '◌̛' : token)
  return next
}

export function sentenceText(tokens: string[]) {
  return tokens.join(' ')
}

export function loadSettings(
  fallback: Settings,
  storageKey: string,
): Settings {
  try {
    const raw = window.localStorage.getItem(storageKey)
    if (!raw) return fallback
    const parsed = JSON.parse(raw) as Partial<Settings>
    return {
      ...fallback,
      ...parsed,
      confidenceThreshold: clamp(
        Number(parsed.confidenceThreshold ?? fallback.confidenceThreshold),
        0.1,
        0.99,
      ),
      smoothingWindow: clamp(
        Math.round(
          Number(parsed.smoothingWindow ?? fallback.smoothingWindow),
        ),
        1,
        15,
      ),
      captureIntervalMs: clamp(
        Math.round(
          Number(parsed.captureIntervalMs ?? fallback.captureIntervalMs),
        ),
        120,
        1500,
      ),
    }
  } catch {
    return fallback
  }
}

export function saveSettings(settings: Settings, storageKey: string) {
  try {
    window.localStorage.setItem(storageKey, JSON.stringify(settings))
  } catch {
    // Private browsing or quota errors are non-fatal.
  }
}
