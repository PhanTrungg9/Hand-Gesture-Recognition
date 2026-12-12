import type { HealthResponse, RecognizeResponse } from '../types'

function normaliseBaseUrl(value: string): string {
  return value.trim().replace(/\/+$/, '')
}

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string }
    if (body.detail) return body.detail
  } catch {
    // The response was not JSON.
  }
  return `${response.status} ${response.statusText}`.trim()
}

export async function getHealth(
  apiUrl: string,
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const response = await fetch(`${normaliseBaseUrl(apiUrl)}/api/health`, {
    signal,
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    throw new Error(await readError(response))
  }
  return (await response.json()) as HealthResponse
}

export async function recognizeFrame(
  apiUrl: string,
  frame: Blob,
  signal?: AbortSignal,
): Promise<RecognizeResponse> {
  const response = await fetch(
    `${normaliseBaseUrl(apiUrl)}/api/recognize`,
    {
      method: 'POST',
      body: frame,
      signal,
      headers: { 'Content-Type': 'image/jpeg' },
    },
  )
  if (!response.ok) {
    throw new Error(await readError(response))
  }
  return (await response.json()) as RecognizeResponse
}

export function apiUrlLabel(apiUrl: string): string {
  try {
    return new URL(normaliseBaseUrl(apiUrl)).host
  } catch {
    return apiUrl
  }
}
