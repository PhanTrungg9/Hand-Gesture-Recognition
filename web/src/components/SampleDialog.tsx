import { Hand, ImageIcon, Info, ScanLine, X } from 'lucide-react'
import { useEffect } from 'react'
import { LABEL_HINTS } from '../lib/constants'
import { sampleImageSrc } from '../lib/sampleImages'
import type { HandSample } from '../lib/samples'
import { cn } from '../lib/utils'
import { HandSkeleton } from './HandSkeleton'

type SampleDialogProps = {
  sample: HandSample | null
  onClose: () => void
}

export function SampleDialog({ sample, onClose }: SampleDialogProps) {
  useEffect(() => {
    if (!sample) return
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
  }, [onClose, sample])

  if (!sample) return null

  const isMark = sample.label.startsWith('DẤU')
  const imageSrc = sampleImageSrc(sample.label)
  const hint =
    LABEL_HINTS[sample.label] ??
    'Đây là mẫu bàn tay tham khảo được chọn từ dữ liệu huấn luyện 25 lớp.'

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-black/70 p-0 sm:items-center sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={`Mẫu ký hiệu ${sample.label}`}
    >
      <button
        type="button"
        className="absolute inset-0 cursor-default focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
        onClick={onClose}
        aria-label="Đóng mẫu ký hiệu"
      />

      <div className="panel-elevated relative max-h-[92vh] w-full max-w-4xl overflow-y-auto rounded-t-lg p-4 sm:rounded-lg sm:p-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted">
              <Hand className="size-3.5" aria-hidden="true" />
              Mẫu ký hiệu
            </p>
            <h2
              className={cn(
                'mt-1 font-semibold leading-none tracking-[-0.045em] text-foreground',
                isMark ? 'text-2xl' : 'text-4xl',
              )}
            >
              {sample.label}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="grid size-8 place-items-center rounded-md border border-border bg-interactive text-muted transition-colors duration-150 motion-reduce:transition-none hover:bg-surface hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
            aria-label="Đóng"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        </div>

        <div className="mt-4 grid gap-4 lg:grid-cols-12">
          <div className="flex flex-col justify-between rounded-md border border-border bg-surface p-4 lg:col-span-4">
            <div>
              <p className="text-xs font-medium uppercase tracking-wider text-muted">
                Cách xem mẫu
              </p>
              <p className="mt-2 text-sm leading-6 text-muted">
                So sánh ảnh mẫu với phần landmark, sau đó đặt bàn tay vào khung
                camera và giữ yên khoảng 1 giây.
              </p>
            </div>
            <div className="mt-4 space-y-2">
              <span className="inline-flex items-center gap-2 rounded-full border border-border bg-background px-3 py-1.5 text-xs text-muted">
                <Hand className="size-3.5 text-accent" aria-hidden="true" />
                {sample.handedness === 'Left' ? 'Mẫu tay trái' : 'Mẫu tay phải'}
              </span>
              <p className="flex items-start gap-2 text-xs leading-5 text-muted">
                <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                {hint}
              </p>
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:col-span-8">
            <div className="relative grid min-h-64 place-items-center overflow-hidden rounded-md border border-sample-line bg-sample-paper p-4">
              {imageSrc ? (
                <img
                  src={imageSrc}
                  alt={`Ảnh mẫu ký hiệu ${sample.label}`}
                  className="relative z-10 h-60 w-full object-contain mix-blend-multiply"
                />
              ) : (
                <p className="text-xs text-sample-ink">Chưa có ảnh mẫu</p>
              )}
              <span className="absolute left-3 top-3 z-20 inline-flex items-center gap-1.5 rounded-full border border-sample-line bg-sample-paper/90 px-2.5 py-1 text-xs font-medium uppercase tracking-wider text-sample-ink">
                <ImageIcon className="size-3" aria-hidden="true" />
                Ảnh mẫu
              </span>
            </div>

            <div className="relative grid min-h-64 place-items-center overflow-hidden rounded-md border border-border bg-background p-4">
              <HandSkeleton
                sample={sample}
                className="relative z-10 h-60 w-full"
              />
              <span className="absolute left-3 top-3 z-20 inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-2.5 py-1 text-xs font-medium uppercase tracking-wider text-muted">
                <ScanLine className="size-3" aria-hidden="true" />
                Landmark
              </span>
            </div>
          </div>
        </div>

        <div className="mt-4 flex items-start gap-2 border-t border-border pt-3 text-xs leading-5 text-muted">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          <p>
            Ảnh mẫu được cắt từ bảng ký hiệu tham khảo; phần landmark là mẫu
            trong bộ dữ liệu huấn luyện nên có thể khác ảnh mẫu. Góc tay cũng
            có thể thay đổi tùy người thực hiện.
          </p>
        </div>

        <div className="mt-4 flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="inline-flex h-9 items-center rounded-md bg-accent px-4 text-sm font-medium text-accent-foreground transition-colors duration-150 motion-reduce:transition-none hover:bg-accent/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface-elevated active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none"
          >
            Đã hiểu
          </button>
        </div>
      </div>
    </div>
  )
}
