import {
  ArrowRight,
  Camera,
  CheckCircle2,
  Code2,
  Hand,
  ShieldCheck,
  WifiOff,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlphabetSection } from './components/AlphabetSection'
import { CameraStage } from './components/CameraStage'
import { Header } from './components/Header'
import { PredictionPanel } from './components/PredictionPanel'
import { SettingsDialog } from './components/SettingsDialog'
import { TranscriptPanel } from './components/TranscriptPanel'
import { useRecognition } from './hooks/useRecognition'
import { apiUrlLabel, getHealth } from './lib/api'
import {
  DEFAULT_SETTINGS,
  STORAGE_KEY,
  VSL_LABELS,
} from './lib/constants'
import {
  applyDiacritic,
  cn,
  formatAccuracy,
  loadSettings,
  saveSettings,
  sentenceText,
} from './lib/utils'
import type { ApiStatus, HealthResponse, Settings } from './types'

const apiStatusLabel: Record<ApiStatus, string> = {
  checking: 'Đang kiểm tra',
  online: 'Online',
  offline: 'Mất kết nối',
}

const apiStatusDot: Record<ApiStatus, string> = {
  checking: 'bg-warning',
  online: 'bg-success',
  offline: 'bg-danger',
}

function App() {
  const [settings, setSettings] = useState<Settings>(() =>
    loadSettings(DEFAULT_SETTINGS, STORAGE_KEY),
  )
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking')
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [tokens, setTokens] = useState<string[]>([])
  const [copied, setCopied] = useState(false)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const stableRef = useRef<{
    label: string | null
    since: number
    added: boolean
  }>({ label: null, since: 0, added: false })

  const labels = useMemo(
    () => health?.labels ?? [...VSL_LABELS],
    [health],
  )

  const {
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
  } = useRecognition(settings, labels)

  useEffect(() => {
    saveSettings(settings, STORAGE_KEY)
  }, [settings])

  useEffect(() => {
    let cancelled = false
    const controller = new AbortController()

    const check = async () => {
      try {
        const result = await getHealth(settings.apiUrl, controller.signal)
        if (cancelled) return
        setHealth(result)
        setApiStatus('online')
      } catch {
        if (cancelled || controller.signal.aborted) return
        setApiStatus('offline')
      }
    }

    void check()
    const timer = window.setInterval(() => {
      void check()
    }, 15000)

    return () => {
      cancelled = true
      controller.abort()
      window.clearInterval(timer)
    }
  }, [settings.apiUrl])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const addToken = useCallback((label: string) => {
    setTokens((current) => applyDiacritic(current, label))
  }, [])

  const primary = snapshot?.hands[0]

  useEffect(() => {
    if (
      !settings.autoAdd ||
      !primary ||
      primary.smoothed_confidence < settings.confidenceThreshold
    ) {
      stableRef.current = { label: null, since: 0, added: false }
      return
    }

    const now = Date.now()
    if (stableRef.current.label !== primary.smoothed_label) {
      stableRef.current = {
        label: primary.smoothed_label,
        since: now,
        added: false,
      }
      return
    }

    if (
      !stableRef.current.added &&
      now - stableRef.current.since >= 1000
    ) {
      addToken(primary.smoothed_label)
      stableRef.current.added = true
    }
  }, [
    addToken,
    primary,
    settings.autoAdd,
    settings.confidenceThreshold,
  ])

  const handleAddCurrent = () => {
    if (!primary || primary.smoothed_confidence < settings.confidenceThreshold) {
      return
    }
    addToken(primary.smoothed_label)
    stableRef.current = {
      label: primary.smoothed_label,
      since: Date.now(),
      added: true,
    }
  }

  const handleCopy = async () => {
    if (!tokens.length) return
    try {
      await navigator.clipboard.writeText(sentenceText(tokens))
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      setCopied(false)
    }
  }

  const handleUpload = (file: File) => {
    stop()
    setPreviewUrl((current) => {
      if (current) URL.revokeObjectURL(current)
      return URL.createObjectURL(file)
    })
    void recognizeFile(file)
  }

  const clearPreview = () => {
    setPreviewUrl((current) => {
      if (current) URL.revokeObjectURL(current)
      return null
    })
  }

  const handleStart = () => {
    clearPreview()
    void start()
  }

  const handleToggleCamera = () => {
    clearPreview()
    void toggleCamera()
  }

  const scrollToCamera = () => {
    document.getElementById('recognize')?.scrollIntoView({
      behavior: 'smooth',
      block: 'start',
    })
  }

  const accuracy = formatAccuracy(health?.test_accuracy)
  const latency = snapshot?.latency_ms
  const runtimeModel = health?.model ?? 'keypoint_classifier_vi'

  return (
    <div id="top" className="min-h-screen bg-background text-foreground">
      <Header
        apiUrl={settings.apiUrl}
        apiStatus={apiStatus}
        health={health}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <main className="mx-auto w-full max-w-[1200px] px-4 pb-16 sm:px-6">
        <section className="grid gap-8 border-b border-border py-10 lg:grid-cols-12 lg:gap-4 lg:py-14">
          <div className="lg:col-span-7">
            <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted">
              <span className="h-3 w-px bg-accent" aria-hidden="true" />
              VSL 25 · Real-time recognition
            </p>
            <h1 className="mt-4 max-w-[18ch] text-3xl font-semibold leading-[1.08] tracking-tighter text-foreground sm:text-4xl">
              Nhận diện ngôn ngữ ký hiệu Việt Nam
            </h1>
            <p className="mt-4 max-w-prose text-sm leading-6 text-muted">
              23 chữ cái và 2 dấu thanh, nhận diện qua webcam với landmark
              MediaPipe và model TFLite 25 lớp. Kết quả được làm mượt và ghép
              thành câu ngay trên trình duyệt.
            </p>

            <div className="mt-6 flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  scrollToCamera()
                  handleStart()
                }}
                disabled={isStarting}
                className="inline-flex h-10 items-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-accent-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-accent/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-wait disabled:opacity-60 motion-reduce:transform-none"
              >
                <Camera className="size-4" aria-hidden="true" />
                Bắt đầu nhận diện
                <ArrowRight className="size-4" aria-hidden="true" />
              </button>
              <a
                href="#alphabet"
                className="inline-flex h-10 items-center gap-2 rounded-md border border-border bg-interactive px-4 text-sm font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
              >
                <Hand className="size-4" aria-hidden="true" />
                Xem bảng chữ
              </a>
            </div>

            <div className="mt-8 grid max-w-lg grid-cols-3 divide-x divide-border border-y border-border">
              <HeroStat label="Lớp ký hiệu" value="25" />
              <HeroStat label="Độ chính xác test" value={accuracy} />
              <HeroStat
                label="Độ trễ API"
                value={latency ? `${latency.toFixed(0)} ms` : '—'}
              />
            </div>
          </div>

          <div className="lg:col-span-5">
            <section
              className="panel rounded-lg"
              aria-labelledby="runtime-heading"
            >
              <div className="flex items-start justify-between gap-4 border-b border-border px-4 py-3">
                <div>
                  <h2
                    id="runtime-heading"
                    className="text-sm font-medium text-foreground"
                  >
                    Runtime
                  </h2>
                  <p className="mt-0.5 text-xs text-muted">
                    Backend local · frame JPEG
                  </p>
                </div>
                <span className="inline-flex items-center gap-1.5 text-xs text-muted">
                  <span
                    className={cn(
                      'size-1.5 rounded-full',
                      apiStatusDot[apiStatus],
                    )}
                    aria-hidden="true"
                  />
                  {apiStatusLabel[apiStatus]}
                </span>
              </div>

              <dl className="divide-y divide-border px-4">
                <RuntimeRow label="Model" value={runtimeModel} />
                <RuntimeRow
                  label="Số lớp"
                  value={String(health?.num_classes ?? 25)}
                />
                <RuntimeRow label="Test accuracy" value={accuracy} />
                <RuntimeRow
                  label="Độ trễ API"
                  value={latency ? `${latency.toFixed(0)} ms` : '—'}
                />
              </dl>

              <div className="border-t border-border px-4 py-3">
                <p className="truncate font-mono text-xs tabular-nums text-muted">
                  {apiUrlLabel(settings.apiUrl)}
                </p>
                <p className="mt-1 text-xs leading-5 text-muted">
                  Pipeline: landmark 21 điểm → chuẩn hoá → classifier 25 lớp.
                </p>
              </div>
            </section>
          </div>
        </section>

        {apiStatus === 'offline' ? (
          <div className="mt-6 flex flex-col gap-3 rounded-md border border-warning/30 bg-surface px-4 py-3 text-sm sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-start gap-2">
              <WifiOff
                className="mt-0.5 size-4 shrink-0 text-warning"
                aria-hidden="true"
              />
              <p className="leading-6 text-muted">
                Chưa kết nối được backend. Chạy{' '}
                <code className="rounded-sm bg-background px-1.5 py-0.5 font-mono text-xs text-foreground">
                  server.bat
                </code>{' '}
                rồi kiểm tra lại địa chỉ API trong cài đặt.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="h-8 shrink-0 rounded-md border border-warning/40 px-3 text-xs font-medium text-warning transition-colors duration-150 motion-reduce:transition-none hover:bg-warning/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
            >
              Mở cài đặt
            </button>
          </div>
        ) : null}

        <section id="recognize" className="scroll-mt-20 pt-10">
          <div className="flex flex-wrap items-end justify-between gap-3 border-b border-border pb-4">
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-muted">
                Nhận diện trực tiếp
              </p>
              <h2 className="mt-1 text-xl font-semibold text-foreground sm:text-2xl">
                Camera & kết quả
              </h2>
            </div>
            <p className="flex items-center gap-1.5 text-xs text-muted">
              <CheckCircle2
                className="size-3.5 text-success"
                aria-hidden="true"
              />
              Ảnh được xử lý bởi backend local, không lưu trữ
            </p>
          </div>

          <div className="mt-4 grid gap-4 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <CameraStage
                videoRef={videoRef}
                overlayCanvasRef={overlayCanvasRef}
                captureCanvasRef={captureCanvasRef}
                isStreaming={isStreaming}
                isStarting={isStarting}
                apiStatus={apiStatus}
                snapshot={snapshot}
                settings={settings}
                error={error}
                facingMode={facingMode}
                previewUrl={previewUrl}
                onStart={handleStart}
                onStop={stop}
                onToggleCamera={handleToggleCamera}
                onUpload={handleUpload}
                onClearPreview={clearPreview}
                onOpenSettings={() => setSettingsOpen(true)}
              />
            </div>

            <div className="flex flex-col gap-4 lg:col-span-5">
              <PredictionPanel
                snapshot={snapshot}
                threshold={settings.confidenceThreshold}
                fps={fps}
                onAddCurrent={handleAddCurrent}
                onClear={clearResult}
              />
              <TranscriptPanel
                tokens={tokens}
                autoAdd={settings.autoAdd}
                copied={copied}
                onCopy={() => void handleCopy()}
                onBackspace={() =>
                  setTokens((current) => current.slice(0, -1))
                }
                onClear={() => setTokens([])}
              />
            </div>
          </div>
        </section>

        <AlphabetSection />
      </main>

      <footer className="border-t border-border">
        <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-3 px-4 py-8 text-xs text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <p>
            VSL Studio · Vietnamese Sign Language recognition · MediaPipe +
            TensorFlow Lite
          </p>
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck className="size-3.5" aria-hidden="true" />
              Dữ liệu huấn luyện CC BY 4.0
            </span>
            <a
              href="https://github.com/PhanTrungg9/Hand-Gesture-Recognition"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-sm transition-colors duration-150 motion-reduce:transition-none hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
            >
              <Code2 className="size-3.5" aria-hidden="true" />
              GitHub
            </a>
          </div>
        </div>
      </footer>

      <SettingsDialog
        key={settingsOpen ? 'settings-open' : 'settings-closed'}
        open={settingsOpen}
        settings={settings}
        health={health}
        onClose={() => setSettingsOpen(false)}
        onSave={(next) => {
          if (next.apiUrl !== settings.apiUrl) setApiStatus('checking')
          setSettings(next)
        }}
      />
    </div>
  )
}

function RuntimeRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-4 py-2.5">
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="max-w-[24ch] truncate text-right font-mono text-xs tabular-nums text-foreground">
        {value}
      </dd>
    </div>
  )
}

function HeroStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="px-3 py-3 first:pl-0 last:pr-0">
      <p className="text-lg font-semibold tabular-nums text-foreground">
        {value}
      </p>
      <p className="mt-0.5 text-xs text-muted">{label}</p>
    </div>
  )
}

export default App
