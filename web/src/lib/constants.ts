export const VSL_LABELS = [
  'a',
  'b',
  'c',
  'd',
  'đ',
  'e',
  'g',
  'h',
  'i',
  'k',
  'l',
  'm',
  'n',
  'o',
  'p',
  'q',
  'r',
  's',
  't',
  'u',
  'v',
  'x',
  'y',
  'DẤU MŨ',
  'DẤU MÓC',
] as const

export const ALPHABET = VSL_LABELS.slice(0, 23)
export const DIACRITICS = VSL_LABELS.slice(23)

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  [13, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  [0, 17],
]

export const DEFAULT_SETTINGS = {
  apiUrl: (import.meta.env.VITE_API_URL as string | undefined) ??
    'http://localhost:8000',
  confidenceThreshold: 0.55,
  smoothingWindow: 7,
  captureIntervalMs: 260,
  autoAdd: true,
  mirrorPreview: true,
}

export const STORAGE_KEY = 'vsl-web-settings-v1'

export const LABEL_HINTS: Record<string, string> = {
  'DẤU MŨ': 'Dấu mũ: â, ê, ô',
  'DẤU MÓC': 'Dấu móc: ơ, ư',
}
