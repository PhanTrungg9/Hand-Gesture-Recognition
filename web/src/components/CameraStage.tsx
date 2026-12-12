import {
  Camera,
  CameraOff,
  ImagePlus,
  Loader2,
  ScanLine,
  Settings2,
  SwitchCamera,
  Timer,
  Upload,
  WifiOff,
  X,
} from 'lucide-react'
import { useRef } from 'react'
import { cn, percent } from '../lib/utils'
import type { ApiStatus, RecognitionSnapshot, Settings } from '../types'

type CameraStageProps = {
  videoRef: React.RefObject<HTMLVideoElement | null>
  overlayCanvasRef: React.RefObject<HTMLCanvasElement | null>
  captureCanvasRef: React.RefObject<HTMLCanvasElement | null>
  isStreaming: boolean
  isStarting: boolean
  apiStatus: ApiStatus
  snapshot: RecognitionSnapshot | null
  settings: Settings
  error: string | null
  facingMode: 'user' | 'environment'
  previewUrl: string | null
  onStart: () => void
  onStop: () => void
  onToggleCamera: () => void
  onUpload: (file: File) => void
  onClearPreview: () => void
  onOpenSettings: () => void
}

export function CameraStage({
  videoRef,
  overlayCanvasRef,
  captureCanvasRef,
  isStreaming,
  isStarting,
  apiStatus,
  snapshot,
  settings,
  error,
  facingMode,
  previewUrl,
  onStart,
  onStop,
  onToggleCamera,
  onUpload,
  onClearPreview,
  onOpenSettings,
}: CameraStageProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const primary = snapshot?.hands[0]
  const mirror = settings.mirrorPreview

  return (
    <section className="panel overflow-hidden rounded-lg">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
        <div className="flex items-center gap-3">
          <span className="grid size-8 place-items-center rounded-md border border-border bg-surface-elevated text-muted">
            <Camera className="size-4" aria-hidden="true" />
          </span>
          <div>
            <p className="text-sm font-medium text-foreground">
              Camera trực tiếp
            </p>
            <p className="text-xs text-muted">
              {isStreaming
                ? `${facingMode === 'user' ? 'Camera trước' : 'Camera sau'} · ${percent(primary?.smoothed_confidence ?? 0)}`
                : previewUrl
                  ? 'Ảnh đã tải lên'
                  : 'Chưa bật camera'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span
            className={cn(
              'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium',
              isStreaming
                ? 'border-success/30 text-success'
                : 'border-border text-muted',
            )}
          >
            <span
              className={cn(
                'status-dot size-1.5',
                isStreaming ? 'bg-success' : 'bg-muted',
              )}
              aria-hidden="true"
            />
            {isStreaming ? 'Đang bật' : 'Đang tắt'}
          </span>
          <button
            type="button"
            onClick={onToggleCamera}
            disabled={isStarting}
            className="inline-flex size-8 items-center justify-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
            aria-label="Đổi camera"
            title="Đổi camera"
          >
            <SwitchCamera className="size-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex size-8 items-center justify-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px motion-reduce:transform-none"
            aria-label="Tải ảnh lên"
            title="Tải ảnh lên"
          >
            <ImagePlus className="size-4" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={onOpenSettings}
            className="inline-flex size-8 items-center justify-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px motion-reduce:transform-none"
            aria-label="Cài đặt"
            title="Cài đặt"
          >
            <Settings2 className="size-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="relative aspect-video overflow-hidden bg-background">
        <video
          ref={videoRef}
          playsInline
          muted
          className={cn(
            'absolute inset-0 h-full w-full object-cover transition-opacity duration-150',
            isStreaming && !previewUrl ? 'opacity-100' : 'opacity-0',
          )}
          style={{ transform: mirror ? 'scaleX(-1)' : undefined }}
        />
        <canvas
          ref={overlayCanvasRef}
          className={cn(
            'absolute inset-0 h-full w-full object-cover transition-opacity duration-150',
            isStreaming && !previewUrl ? 'opacity-100' : 'opacity-0',
          )}
        />
        <canvas ref={captureCanvasRef} className="hidden" />

        <div className="absolute left-3 top-3 z-20 inline-flex items-center gap-2 rounded-md border border-border bg-background px-2.5 py-1.5 text-xs font-medium text-muted shadow-sm">
          <Timer className="size-3.5 text-info" aria-hidden="true" />
          <span
            className={cn(
              'status-dot size-1.5',
              apiStatus === 'online'
                ? 'bg-success'
                : apiStatus === 'checking'
                  ? 'bg-warning'
                  : 'bg-danger',
            )}
            aria-hidden="true"
          />
          <span className="tabular-nums">
            {apiStatus === 'offline'
              ? 'API offline'
              : `API ${snapshot ? `${snapshot.latency_ms.toFixed(0)} ms` : '— ms'}`}
          </span>
        </div>

        {isStreaming && !previewUrl ? (
          <button
            type="button"
            onClick={onStop}
            className="absolute right-3 top-3 z-20 inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-background px-2.5 text-xs font-medium text-foreground shadow-sm transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px motion-reduce:transform-none"
          >
            <CameraOff
              className="size-3.5 text-danger"
              aria-hidden="true"
            />
            Tắt camera
          </button>
        ) : null}

        {previewUrl ? (
          <div className="absolute inset-0 grid place-items-center bg-background p-3">
            <img
              src={previewUrl}
              alt="Ảnh đã tải lên"
              className="max-h-full max-w-full rounded-md object-contain"
            />
            <button
              type="button"
              onClick={onClearPreview}
              className="absolute right-3 top-3 inline-flex size-8 items-center justify-center rounded-md border border-border bg-background text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
              aria-label="Đóng ảnh"
            >
              <X className="size-4" aria-hidden="true" />
            </button>
          </div>
        ) : null}

        {!isStreaming && !previewUrl ? (
          <div className="absolute inset-0 grid place-items-center px-6 text-center">
            <div className="max-w-sm">
              <div className="mx-auto grid size-14 place-items-center rounded-lg border border-border bg-surface text-muted">
                <ScanLine className="size-6" aria-hidden="true" />
              </div>
              <h3 className="mt-4 text-base font-medium text-foreground">
                Đưa tay vào khung hình
              </h3>
              <p className="mx-auto mt-2 max-w-sm text-sm leading-6 text-muted">
                Bật camera để nhận diện 23 chữ cái và 2 dấu tiếng Việt theo thời
                gian thực.
              </p>
              <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={onStart}
                  disabled={isStarting}
                  className="inline-flex h-10 items-center gap-2 rounded-md bg-accent px-4 text-sm font-medium text-accent-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-accent/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-wait disabled:opacity-60 motion-reduce:transform-none"
                >
                  {isStarting ? (
                    <Loader2
                      className="size-4 animate-spin"
                      aria-hidden="true"
                    />
                  ) : (
                    <Camera className="size-4" aria-hidden="true" />
                  )}
                  {isStarting ? 'Đang mở camera...' : 'Bật camera'}
                </button>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex h-10 items-center gap-2 rounded-md border border-border bg-interactive px-4 text-sm font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px motion-reduce:transform-none"
                >
                  <Upload className="size-4" aria-hidden="true" />
                  Tải ảnh thử
                </button>
              </div>
            </div>
          </div>
        ) : null}

        {primary ? (
          <div className="pointer-events-none absolute bottom-3 left-3 max-w-[calc(100%-1.5rem)]">
            <div className="flex items-center gap-3 rounded-md border border-border bg-background px-3 py-2 shadow-sm">
              <span className="grid min-w-10 place-items-center rounded-sm bg-accent px-2 py-1 text-lg font-semibold text-accent-foreground">
                {primary.smoothed_display_label}
              </span>
              <div>
                <p className="text-xs font-medium text-foreground">
                  {primary.handedness === 'Left' ? 'Tay trái' : 'Tay phải'} ·{' '}
                  <span className="tabular-nums">
                    {percent(primary.smoothed_confidence)}
                  </span>
                </p>
                <p className="text-xs text-muted">
                  {primary.samples} mẫu trong cửa sổ làm mượt
                </p>
              </div>
            </div>
          </div>
        ) : null}

        {error ? (
          <div className="absolute inset-x-3 bottom-3 flex items-start gap-2 rounded-md border border-danger/30 bg-background p-3 text-xs text-foreground shadow-md">
            <WifiOff
              className="mt-0.5 size-3.5 shrink-0 text-danger"
              aria-hidden="true"
            />
            <p className="min-w-0 flex-1 leading-5">{error}</p>
            <button
              type="button"
              onClick={onOpenSettings}
              className="h-7 shrink-0 rounded-sm border border-danger/40 px-2 text-xs font-medium text-danger transition-colors duration-150 motion-reduce:transition-none hover:bg-danger/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
            >
              Kiểm tra API
            </button>
          </div>
        ) : null}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border px-4 py-3">
        <div className="flex items-center gap-2 text-xs text-muted">
          {snapshot ? (
            <span className="rounded-md border border-border bg-background px-2.5 py-1 tabular-nums">
              Frame {snapshot.image.width}×{snapshot.image.height}
            </span>
          ) : (
            <span>Camera chưa có dữ liệu</span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {isStreaming ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-success">
              <span
                className="status-dot size-1.5 bg-success"
                aria-hidden="true"
              />
              Camera đang bật
            </span>
          ) : (
            <button
              type="button"
              onClick={onStart}
              disabled={isStarting}
              className="inline-flex h-8 items-center gap-2 rounded-md border border-border bg-interactive px-3 text-xs font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-wait disabled:opacity-60 motion-reduce:transform-none"
            >
              {isStarting ? (
                <Loader2
                  className="size-3.5 animate-spin"
                  aria-hidden="true"
                />
              ) : (
                <Camera className="size-3.5" aria-hidden="true" />
              )}
              {isStarting ? 'Đang mở...' : 'Bật camera'}
            </button>
          )}
        </div>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        aria-label="Tải ảnh lên để nhận diện"
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) onUpload(file)
          event.target.value = ''
        }}
      />
    </section>
  )
}
