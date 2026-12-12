export type ApiStatus = 'checking' | 'online' | 'offline'

export type TopPrediction = {
  class_id: number
  label: string
  display_label: string
  confidence: number
}

export type NormalizedPoint = {
  x: number
  y: number
}

export type NormalizedBox = {
  x1: number
  y1: number
  x2: number
  y2: number
}

export type HandPrediction = {
  handedness: 'Left' | 'Right'
  raw_handedness: string
  handedness_score: number
  label: string
  display_label: string
  confidence: number
  top: TopPrediction[]
  landmarks: NormalizedPoint[]
  bbox: NormalizedBox
}

export type RecognizeResponse = {
  hands: HandPrediction[]
  image: {
    width: number
    height: number
  }
  latency_ms: number
  model: {
    name: string
    num_classes: number
    test_accuracy?: number | null
  }
}

export type HealthResponse = {
  status: string
  uptime_seconds: number
  num_classes: number
  labels: string[]
  model: string
  test_accuracy?: number | null
  preprocess_version: number
}

export type SmoothedHand = HandPrediction & {
  smoothed_label: string
  smoothed_display_label: string
  smoothed_confidence: number
  samples: number
}

export type RecognitionSnapshot = {
  hands: SmoothedHand[]
  latency_ms: number
  image: {
    width: number
    height: number
  }
  received_at: number
}

export type Settings = {
  apiUrl: string
  confidenceThreshold: number
  smoothingWindow: number
  captureIntervalMs: number
  autoAdd: boolean
  mirrorPreview: boolean
}
