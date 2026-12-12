import {
  AlertTriangle,
  BadgeCheck,
  Gauge,
  Hand,
  Plus,
  RotateCcw,
  Target,
} from 'lucide-react'
import { cn, percent } from '../lib/utils'
import type { RecognitionSnapshot } from '../types'

type PredictionPanelProps = {
  snapshot: RecognitionSnapshot | null
  threshold: number
  fps: number
  onAddCurrent: () => void
  onClear: () => void
}

export function PredictionPanel({
  snapshot,
  threshold,
  fps,
  onAddCurrent,
  onClear,
}: PredictionPanelProps) {
  const primary = snapshot?.hands[0]
  const belowThreshold = primary
    ? primary.smoothed_confidence < threshold
    : true
  const isMark =
    primary && ['DẤU MŨ', 'DẤU MÓC'].includes(primary.smoothed_label)

  return (
    <section className="panel flex flex-col rounded-lg p-4 sm:p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-muted">
            Kết quả nhận diện
          </p>
          <h2 className="mt-1 text-base font-medium text-foreground">
            Ký hiệu hiện tại
          </h2>
        </div>
        <span className="inline-flex h-7 items-center gap-1.5 rounded-sm border border-border bg-background px-2.5 text-xs tabular-nums text-muted">
          <Gauge className="size-3.5" aria-hidden="true" />
          {fps ? `${fps.toFixed(1)} FPS` : '— FPS'}
        </span>
      </div>

      {primary ? (
        <div className="mt-4 flex-1">
          <div className="rounded-md border border-border bg-background p-4">
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <p
                  className={cn(
                    'font-semibold leading-none tracking-[-0.045em] text-foreground',
                    isMark ? 'text-3xl' : 'text-6xl sm:text-7xl',
                  )}
                >
                  {primary.smoothed_display_label}
                </p>
                <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-muted">
                  <span className="inline-flex items-center gap-1.5">
                    <Hand className="size-3.5" aria-hidden="true" />
                    {primary.handedness === 'Left' ? 'Tay trái' : 'Tay phải'}
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <Target className="size-3.5" aria-hidden="true" />
                    <span className="tabular-nums">
                      {percent(primary.smoothed_confidence)}
                    </span>
                  </span>
                  {belowThreshold ? (
                    <span className="inline-flex items-center gap-1 text-warning">
                      <AlertTriangle
                        className="size-3.5"
                        aria-hidden="true"
                      />
                      Dưới ngưỡng
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-success">
                      <BadgeCheck className="size-3.5" aria-hidden="true" />
                      Ổn định
                    </span>
                  )}
                </div>
              </div>
              <div className="shrink-0 text-right">
                <p className="text-xs font-medium uppercase tracking-wider text-muted">
                  Độ tin cậy
                </p>
                <p className="mt-1 text-lg font-semibold tabular-nums text-foreground">
                  {percent(primary.smoothed_confidence)}
                </p>
              </div>
            </div>

            <div className="mt-4 h-1.5 overflow-hidden rounded-sm bg-interactive">
              <div
                className={cn(
                  'h-full rounded-sm transition-[width] duration-150 motion-reduce:transition-none',
                  belowThreshold ? 'bg-warning' : 'bg-accent',
                )}
                style={{
                  width: `${Math.max(3, primary.smoothed_confidence * 100)}%`,
                }}
              />
            </div>

            <div className="mt-4 border-t border-border pt-3">
              <p className="text-xs font-medium uppercase tracking-wider text-muted">
                Top dự đoán
              </p>
              <div className="mt-2 space-y-2">
                {primary.top.slice(0, 3).map((item, index) => (
                  <div
                    key={`${item.class_id}-${index}`}
                    className="flex items-center gap-2"
                  >
                    <span className="w-3 text-right font-mono text-xs tabular-nums text-muted">
                      {index + 1}
                    </span>
                    <span className="w-16 truncate text-sm font-medium text-foreground">
                      {item.display_label}
                    </span>
                    <div className="h-1 flex-1 overflow-hidden rounded-sm bg-interactive">
                      <div
                        className={cn(
                          'h-full rounded-sm',
                          index === 0 ? 'bg-accent' : 'bg-muted/50',
                        )}
                        style={{
                          width: `${Math.max(2, item.confidence * 100)}%`,
                        }}
                      />
                    </div>
                    <span className="w-10 text-right font-mono text-xs tabular-nums text-muted">
                      {percent(item.confidence)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex flex-1 flex-col items-center justify-center py-8 text-center">
          <div className="grid size-14 place-items-center rounded-lg border border-border bg-surface text-muted">
            <Hand className="size-6" aria-hidden="true" />
          </div>
          <h3 className="mt-4 text-base font-medium text-foreground">
            Chưa thấy bàn tay
          </h3>
          <p className="mt-2 max-w-xs text-sm leading-6 text-muted">
            Giữ bàn tay trong khung hình, lòng bàn tay hướng về camera và giữ
            yên khoảng 1 giây.
          </p>
          <p className="mt-4 text-xs text-muted">
            MediaPipe · TFLite · 25 class
          </p>
        </div>
      )}

      <div className="mt-4 grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onAddCurrent}
          disabled={!primary || belowThreshold}
          className="inline-flex h-10 items-center justify-center gap-2 rounded-md bg-accent px-3 text-sm font-medium text-accent-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-accent/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
        >
          <Plus className="size-4" aria-hidden="true" />
          Thêm vào câu
        </button>
        <button
          type="button"
          onClick={onClear}
          className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-border bg-interactive px-3 text-sm font-medium text-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface active:translate-y-px motion-reduce:transform-none"
        >
          <RotateCcw className="size-4" aria-hidden="true" />
          Xóa kết quả
        </button>
      </div>
    </section>
  )
}
