import {
  CheckCircle2,
  Loader2,
  RefreshCw,
  Server,
  SlidersHorizontal,
  X,
  XCircle,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { getHealth } from '../lib/api'
import { cn, formatAccuracy } from '../lib/utils'
import type { HealthResponse, Settings } from '../types'

type TestState =
  | { kind: 'idle' }
  | { kind: 'testing' }
  | { kind: 'ok'; latency: number; classes: number }
  | { kind: 'error'; message: string }

type SettingsDialogProps = {
  open: boolean
  settings: Settings
  health: HealthResponse | null
  onClose: () => void
  onSave: (settings: Settings) => void
}

export function SettingsDialog({
  open,
  settings,
  health,
  onClose,
  onSave,
}: SettingsDialogProps) {
  const [draft, setDraft] = useState(settings)
  const [testState, setTestState] = useState<TestState>({ kind: 'idle' })

  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKeyDown)
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = previousOverflow
    }
  }, [onClose, open])

  if (!open) return null

  const testConnection = async () => {
    setTestState({ kind: 'testing' })
    const started = performance.now()
    try {
      const result = await getHealth(draft.apiUrl)
      setTestState({
        kind: 'ok',
        latency: Math.round(performance.now() - started),
        classes: result.num_classes,
      })
    } catch (error) {
      setTestState({
        kind: 'error',
        message: error instanceof Error ? error.message : 'Không kết nối được',
      })
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-center bg-black/70 p-0 sm:items-center sm:p-6">
      <button
        type="button"
        className="absolute inset-0 cursor-default focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        onClick={onClose}
        aria-label="Đóng cài đặt"
      />
      <div className="panel-elevated relative max-h-[92vh] w-full max-w-2xl overflow-y-auto rounded-t-lg p-4 sm:rounded-lg sm:p-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted">
              <SlidersHorizontal className="size-3.5" aria-hidden="true" />
              Cài đặt
            </p>
            <h2 className="mt-1 text-xl font-semibold text-foreground">
              Tinh chỉnh nhận diện
            </h2>
            <p className="mt-1 text-sm text-muted">
              Các thay đổi được lưu trên trình duyệt này.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="grid size-8 place-items-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px motion-reduce:transform-none"
            aria-label="Đóng"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-5 space-y-5">
          <section>
            <label
              className="text-sm font-medium text-foreground"
              htmlFor="api-url"
            >
              Địa chỉ API backend
            </label>
            <p className="mt-1 text-xs leading-5 text-muted">
              Chạy{' '}
              <code className="rounded-sm bg-background px-1.5 py-0.5 font-mono text-xs text-foreground">
                server.bat
              </code>{' '}
              rồi dùng địa chỉ máy đang chạy backend. Điện thoại cùng Wi-Fi có
              thể dùng IP LAN, ví dụ{' '}
              <code className="rounded-sm bg-background px-1.5 py-0.5 font-mono text-xs text-foreground">
                http://192.168.1.10:8000
              </code>
              .
            </p>
            <div className="mt-3 flex flex-col gap-2 sm:flex-row">
              <div className="relative flex-1">
                <Server
                  className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted"
                  aria-hidden="true"
                />
                <input
                  id="api-url"
                  type="url"
                  aria-label="Địa chỉ API backend"
                  value={draft.apiUrl}
                  onChange={(event) =>
                    setDraft((current) => ({
                      ...current,
                      apiUrl: event.target.value,
                    }))
                  }
                  className="h-10 w-full rounded-md border border-border bg-background py-2 pl-9 pr-3 text-sm text-foreground outline-none transition-colors duration-150 motion-reduce:transition-none placeholder:text-muted/70 focus-visible:border-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated"
                  placeholder="http://localhost:8000"
                />
              </div>
              <button
                type="button"
                onClick={() => void testConnection()}
                disabled={testState.kind === 'testing'}
                className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-border bg-interactive px-4 text-sm font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px disabled:cursor-wait disabled:opacity-60 motion-reduce:transform-none"
              >
                {testState.kind === 'testing' ? (
                  <Loader2
                    className="size-4 animate-spin"
                    aria-hidden="true"
                  />
                ) : (
                  <RefreshCw className="size-4" aria-hidden="true" />
                )}
                Kiểm tra
              </button>
            </div>

            {testState.kind === 'ok' ? (
              <p className="mt-2 flex items-center gap-2 text-xs tabular-nums text-success">
                <CheckCircle2 className="size-4" aria-hidden="true" />
                Kết nối OK · {testState.classes} class · {testState.latency} ms
              </p>
            ) : null}
            {testState.kind === 'error' ? (
              <p className="mt-2 flex items-start gap-2 text-xs leading-5 text-danger">
                <XCircle
                  className="mt-0.5 size-4 shrink-0"
                  aria-hidden="true"
                />
                {testState.message}
              </p>
            ) : null}
          </section>

          <div className="grid gap-4 sm:grid-cols-2">
            <RangeField
              label="Ngưỡng tin cậy"
              value={draft.confidenceThreshold}
              min={0.1}
              max={0.95}
              step={0.05}
              display={`${Math.round(draft.confidenceThreshold * 100)}%`}
              onChange={(value) =>
                setDraft((current) => ({
                  ...current,
                  confidenceThreshold: value,
                }))
              }
            />
            <RangeField
              label="Cửa sổ làm mượt"
              value={draft.smoothingWindow}
              min={1}
              max={15}
              step={1}
              display={`${draft.smoothingWindow} frame`}
              onChange={(value) =>
                setDraft((current) => ({
                  ...current,
                  smoothingWindow: value,
                }))
              }
            />
            <RangeField
              label="Chu kỳ gửi frame"
              value={draft.captureIntervalMs}
              min={120}
              max={1200}
              step={20}
              display={`${draft.captureIntervalMs} ms`}
              onChange={(value) =>
                setDraft((current) => ({
                  ...current,
                  captureIntervalMs: value,
                }))
              }
            />
            <div className="rounded-md border border-border bg-surface p-3">
              <p className="text-xs font-medium text-muted">Model hiện tại</p>
              <p className="mt-1 truncate font-mono text-sm font-medium text-foreground">
                {health?.model ?? 'keypoint_classifier_vi'}
              </p>
              <p className="mt-1 text-xs tabular-nums text-muted">
                {health?.num_classes ?? 25} class · test{' '}
                {formatAccuracy(health?.test_accuracy)}
              </p>
            </div>
          </div>

          <div className="space-y-2">
            <ToggleField
              label="Tự động thêm vào câu"
              description="Giữ ký hiệu ổn định khoảng 1 giây để tự động chèn."
              checked={draft.autoAdd}
              onChange={(checked) =>
                setDraft((current) => ({ ...current, autoAdd: checked }))
              }
            />
            <ToggleField
              label="Gương camera trước"
              description="Chỉ đổi hình hiển thị; ảnh gửi lên model không bị lật."
              checked={draft.mirrorPreview}
              onChange={(checked) =>
                setDraft((current) => ({ ...current, mirrorPreview: checked }))
              }
            />
          </div>
        </div>

        <div className="mt-6 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
          <button
            type="button"
            onClick={onClose}
            className="h-10 rounded-md border border-border bg-interactive px-4 text-sm font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px motion-reduce:transform-none"
          >
            Hủy
          </button>
          <button
            type="button"
            onClick={() => {
              onSave(draft)
              onClose()
            }}
            className="h-10 rounded-md bg-accent px-4 text-sm font-medium text-accent-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-accent/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px motion-reduce:transform-none"
          >
            Lưu cài đặt
          </button>
        </div>
      </div>
    </div>
  )
}

function RangeField({
  label,
  value,
  min,
  max,
  step,
  display,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  display: string
  onChange: (value: number) => void
}) {
  return (
    <label className="block rounded-md border border-border bg-surface p-3">
      <span className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted">{label}</span>
        <span className="font-mono text-xs tabular-nums text-foreground">
          {display}
        </span>
      </span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-3 w-full accent-accent"
      />
    </label>
  )
}

function ToggleField({
  label,
  description,
  checked,
  onChange,
}: {
  label: string
  description: string
  checked: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-4 rounded-md border border-border bg-surface p-3 transition-colors duration-150 motion-reduce:transition-none focus-within:ring-2 focus-within:ring-accent focus-within:ring-offset-2 focus-within:ring-offset-surface-elevated">
      <span>
        <span className="block text-sm font-medium text-foreground">
          {label}
        </span>
        <span className="mt-0.5 block text-xs leading-5 text-muted">
          {description}
        </span>
      </span>
      <span
        className={cn(
          'relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors duration-150 motion-reduce:transition-none',
          checked ? 'border-accent bg-accent' : 'border-border bg-interactive',
        )}
      >
        <input
          type="checkbox"
          aria-label={label}
          className="sr-only"
          checked={checked}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span
          className={cn(
            'size-3.5 rounded-full transition-transform duration-150 motion-reduce:transform-none',
            checked
              ? 'translate-x-4 bg-accent-foreground'
              : 'translate-x-1 bg-muted',
          )}
        />
      </span>
    </label>
  )
}
