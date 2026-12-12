import { BookOpen, Camera, Hand, Settings2 } from 'lucide-react'
import { apiUrlLabel } from '../lib/api'
import { cn } from '../lib/utils'
import type { ApiStatus, HealthResponse } from '../types'

type HeaderProps = {
  apiUrl: string
  apiStatus: ApiStatus
  health: HealthResponse | null
  onOpenSettings: () => void
}

const statusStyles: Record<ApiStatus, { dot: string; label: string }> = {
  checking: {
    dot: 'bg-warning',
    label: 'Đang kiểm tra API',
  },
  online: {
    dot: 'bg-success',
    label: 'API sẵn sàng',
  },
  offline: {
    dot: 'bg-danger',
    label: 'Mất kết nối API',
  },
}

export function Header({
  apiUrl,
  apiStatus,
  health,
  onOpenSettings,
}: HeaderProps) {
  const status = statusStyles[apiStatus]

  return (
    <header className="sticky top-0 z-40 border-b border-border bg-background">
      <div className="mx-auto flex h-14 w-full max-w-[1200px] items-center justify-between gap-4 px-4 sm:px-6">
        <a
          href="#top"
          className="flex min-w-0 items-center gap-2.5 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
        >
          <span className="grid size-8 shrink-0 place-items-center rounded-md border border-border bg-surface-elevated text-accent">
            <Hand className="size-4" strokeWidth={2} aria-hidden="true" />
          </span>
          <span className="min-w-0">
            <span className="flex items-center gap-2">
              <span className="truncate text-sm font-medium tracking-tight text-foreground">
                VSL Studio
              </span>
              <span className="hidden rounded-sm border border-border bg-interactive px-2 py-0.5 text-xs font-medium text-muted sm:inline">
                25 lớp
              </span>
            </span>
            <span className="block truncate text-xs text-muted">
              Vietnamese Sign Language
            </span>
          </span>
        </a>

        <nav className="hidden items-center gap-1 lg:flex" aria-label="Điều hướng chính">
          <a
            href="#recognize"
            className="inline-flex h-8 items-center gap-2 rounded-md px-2.5 text-sm font-medium text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-interactive hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
          >
            <Camera className="size-4" aria-hidden="true" />
            Nhận diện
          </a>
          <a
            href="#alphabet"
            className="inline-flex h-8 items-center gap-2 rounded-md px-2.5 text-sm font-medium text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-interactive hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
          >
            <BookOpen className="size-4" aria-hidden="true" />
            Bảng chữ
          </a>
        </nav>

        <div className="flex items-center gap-2">
          <div className="hidden h-8 items-center gap-2 rounded-full border border-border bg-surface px-3 md:flex">
            <span
              className={cn('status-dot size-1.5', status.dot)}
              aria-hidden="true"
            />
            <span className="text-xs font-medium text-muted">
              {status.label}
            </span>
            <span className="max-w-32 truncate font-mono text-xs text-muted">
              {apiUrlLabel(apiUrl)}
            </span>
          </div>
          {health ? (
            <span className="hidden h-8 items-center gap-1 rounded-md border border-border bg-surface px-3 text-xs tabular-nums text-muted xl:inline-flex">
              {health.num_classes} class
              <span className="text-border" aria-hidden="true">
                /
              </span>
              {health.test_accuracy
                ? `${(health.test_accuracy * 100).toFixed(1)}%`
                : '—'}
            </span>
          ) : null}
          <button
            type="button"
            onClick={onOpenSettings}
            className="inline-flex size-8 items-center justify-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
            aria-label="Mở cài đặt"
          >
            <Settings2 className="size-4" aria-hidden="true" />
          </button>
        </div>
      </div>
    </header>
  )
}
