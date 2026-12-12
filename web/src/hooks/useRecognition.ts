import { useCallback, useEffect, useRef, useState } from 'react'
import { recognizeFrame } from '../lib/api'
import { HAND_CONNECTIONS } from '../lib/constants'
import type {
  HandPrediction,
  RecognitionSnapshot,
  Settings,
  SmoothedHand,
} from '../types'

type FacingMode = 'user' | 'environment'

function confidenceColor(confidence: number) {
  if (confidence >= 0.78) return { line: '#34d399', glow: '#34d399' }
  if (confidence >= 0.55) return { line: '#fbbf24', glow: '#fbbf24' }
  return { line: '#fb7185', glow: '#fb7185' }
}

function smoothHands(
  hands: HandPrediction[],
  history: Map<string, Array<{ label: string; display: string; confidence: number }>>,
  windowSize: number,
  labels: string[],
): SmoothedHand[] {
  const seen = new Set<string>()

  return hands.map((hand) => {
    const key = hand.handedness
    seen.add(key)
    const entries = history.get(key) ?? []
    entries.push({
      label: hand.label,
      display: hand.display_label,
      confidence: hand.confidence,
    })
    while (entries.length > windowSize) entries.shift()
    history.set(key, entries)

    const totals = new Map<string, { sum: number; count: number }>()
    for (const entry of entries) {
      const current = totals.get(entry.label) ?? { sum: 0, count: 0 }
      current.sum += entry.confidence
      current.count += 1
      totals.set(entry.label, current)
    }

    let winner = hand.label
    let winnerSum = hand.confidence
    let winnerCount = 1
    for (const [label, value] of totals) {
      if (value.sum > winnerSum) {
        winner = label
        winnerSum = value.sum
        winnerCount = value.count
      }
    }

    const needed = Math.max(2, Math.floor(entries.length / 2) + 1)
    const useMajority = winnerCount >= needed
    const label = useMajority ? winner : hand.label
    const confidence = useMajority
      ? winnerSum / Math.max(1, winnerCount)
      : hand.confidence
    const index = labels.indexOf(label)
    const display = index >= 0 ? labels[index] : hand.display_label

    return {
      ...hand,
      smoothed_label: label,
      smoothed_display_label: display,
      smoothed_confidence: confidence,
      samples: entries.length,
    }
  })
}

export function useRecognition(settings: Settings, labels: string[]) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const loopTimerRef = useRef<number | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const isMountedRef = useRef(true)
  const settingsRef = useRef(settings)
  const labelsRef = useRef(labels)
  const historyRef = useRef(new Map<string, Array<{
    label: string
    display: string
    confidence: number
  }>>())
  const responseTimesRef = useRef<number[]>([])
  const facingModeRef = useRef<FacingMode>('user')

  const [isStreaming, setIsStreaming] = useState(false)
  const [isStarting, setIsStarting] = useState(false)
  const [snapshot, setSnapshot] = useState<RecognitionSnapshot | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [facingMode, setFacingMode] = useState<FacingMode>('user')
  const [fps, setFps] = useState(0)

  useEffect(() => {
    settingsRef.current = settings
  }, [settings])

  useEffect(() => {
    labelsRef.current = labels
  }, [labels])

  const clearResult = useCallback(() => {
    historyRef.current.clear()
    responseTimesRef.current = []
    setSnapshot(null)
    setFps(0)
  }, [])

  const drawOverlay = useCallback(
    (current: RecognitionSnapshot | null) => {
      const canvas = overlayCanvasRef.current
      const video = videoRef.current
      if (!canvas || !video) return

      const width = video.videoWidth || 1280
      const height = video.videoHeight || 720
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
      }

      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.clearRect(0, 0, width, height)
      if (!current) return

      const mirror = settingsRef.current.mirrorPreview
      for (const hand of current.hands) {
        const points = hand.landmarks
        if (points.length < 21) continue
        const color = confidenceColor(hand.smoothed_confidence)
        const project = (point: { x: number; y: number }) => ({
          x: (mirror ? 1 - point.x : point.x) * width,
          y: point.y * height,
        })

        ctx.lineCap = 'round'
        ctx.lineJoin = 'round'
        ctx.lineWidth = Math.max(2, width / 420)
        ctx.strokeStyle = color.line
        ctx.shadowColor = color.glow
        ctx.shadowBlur = 10

        for (const [from, to] of HAND_CONNECTIONS) {
          const a = project(points[from])
          const b = project(points[to])
          ctx.beginPath()
          ctx.moveTo(a.x, a.y)
          ctx.lineTo(b.x, b.y)
          ctx.stroke()
        }

        ctx.shadowBlur = 0
        for (const point of points) {
          const p = project(point)
          ctx.beginPath()
          ctx.fillStyle = '#ffffff'
          ctx.arc(p.x, p.y, Math.max(2.2, width / 360), 0, Math.PI * 2)
          ctx.fill()
        }

        const box = hand.bbox
        const x1 = (mirror ? 1 - box.x2 : box.x1) * width
        const x2 = (mirror ? 1 - box.x1 : box.x2) * width
        const y1 = box.y1 * height
        ctx.strokeStyle = color.line
        ctx.lineWidth = 1.5
        ctx.setLineDash([7, 5])
        ctx.strokeRect(x1, y1, x2 - x1, (box.y2 - box.y1) * height)
        ctx.setLineDash([])
      }
    },
    [],
  )

  useEffect(() => {
    drawOverlay(snapshot)
  }, [drawOverlay, snapshot, settings.mirrorPreview])

  const postFrame = useCallback(async (blob: Blob, source: 'camera' | 'upload') => {
    const controller = new AbortController()
    abortRef.current?.abort()
    abortRef.current = controller
    setError(null)

    try {
      const response = await recognizeFrame(
        settingsRef.current.apiUrl,
        blob,
        controller.signal,
      )
      if (!isMountedRef.current) return

      const smoothed = smoothHands(
        response.hands,
        historyRef.current,
        settingsRef.current.smoothingWindow,
        labelsRef.current,
      )
      const now = performance.now()
      responseTimesRef.current.push(now)
      responseTimesRef.current = responseTimesRef.current.filter(
        (time) => now - time < 2500,
      )
      setFps(
        Math.round(
          (responseTimesRef.current.length / 2.5) * 10,
        ) / 10,
      )
      setSnapshot({
        hands: smoothed,
        latency_ms: response.latency_ms,
        image: response.image,
        received_at: Date.now(),
      })
    } catch (err) {
      if (controller.signal.aborted) return
      if (!isMountedRef.current) return
      const message =
        err instanceof Error ? err.message : 'Không thể gọi API nhận diện'
      setError(message)
      if (source === 'camera') {
        historyRef.current.clear()
      }
    }
  }, [])

  const recognizeFile = useCallback(
    async (file: File) => {
      await postFrame(file, 'upload')
    },
    [postFrame],
  )

  const captureAndRecognize = useCallback(async () => {
    const video = videoRef.current
    const canvas = captureCanvasRef.current
    if (!video || !canvas || video.readyState < 2) return
    const width = video.videoWidth
    const height = video.videoHeight
    if (!width || !height) return
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0, width, height)
    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, 'image/jpeg', 0.72)
    })
    if (blob) {
      await postFrame(blob, 'camera')
    }
  }, [postFrame])

  const stop = useCallback(() => {
    if (loopTimerRef.current !== null) {
      window.clearTimeout(loopTimerRef.current)
      loopTimerRef.current = null
    }
    abortRef.current?.abort()
    abortRef.current = null
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    setIsStreaming(false)
    setIsStarting(false)
    historyRef.current.clear()
    responseTimesRef.current = []
    setFps(0)
    const canvas = overlayCanvasRef.current
    if (canvas) {
      canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
    }
  }, [])

  const runLoop = useCallback(async function runRecognitionLoop() {
    if (!streamRef.current) return
    const started = performance.now()
    await captureAndRecognize()
    const elapsed = performance.now() - started
    if (!streamRef.current) return
    const wait = Math.max(
      40,
      settingsRef.current.captureIntervalMs - elapsed,
    )
    loopTimerRef.current = window.setTimeout(() => {
      void runRecognitionLoop()
    }, wait)
  }, [captureAndRecognize])

  const start = useCallback(
    async (mode: FacingMode = facingModeRef.current) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          'Trình duyệt không hỗ trợ camera. Hãy dùng Chrome/Edge trên localhost hoặc HTTPS.',
        )
        return
      }

      stop()
      facingModeRef.current = mode
      setFacingMode(mode)
      setIsStarting(true)
      setError(null)

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: mode,
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
        })
        if (!isMountedRef.current) {
          stream.getTracks().forEach((track) => track.stop())
          return
        }
        streamRef.current = stream
        const video = videoRef.current
        if (!video) {
          stream.getTracks().forEach((track) => track.stop())
          streamRef.current = null
          return
        }
        video.srcObject = stream
        await video.play()
        setIsStreaming(true)
        setIsStarting(false)
        loopTimerRef.current = window.setTimeout(() => {
          void runLoop()
        }, 120)
      } catch (err) {
        if (!isMountedRef.current) return
        const message =
          err instanceof Error ? err.message : 'Không mở được camera'
        setError(`Không mở được camera: ${message}`)
        setIsStarting(false)
        setIsStreaming(false)
      }
    },
    [runLoop, stop],
  )

  const toggleCamera = useCallback(async () => {
    const next: FacingMode = facingModeRef.current === 'user'
      ? 'environment'
      : 'user'
    stop()
    await start(next)
  }, [start, stop])

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      stop()
    }
  }, [stop])

  return {
    videoRef,
    overlayCanvasRef,
    captureCanvasRef,
    isStreaming,
    isStarting,
    snapshot,
    error,
    fps,
    facingMode,
    start,
    stop,
    toggleCamera,
    clearResult,
    recognizeFile,
  }
}
