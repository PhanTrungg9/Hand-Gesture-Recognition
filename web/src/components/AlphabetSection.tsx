import { BookOpen, Eye, Info, Layers3, MousePointerClick } from 'lucide-react'
import { useState } from 'react'
import { ALPHABET, DIACRITICS, LABEL_HINTS } from '../lib/constants'
import { HAND_SAMPLES, type HandSample } from '../lib/samples'
import { cn } from '../lib/utils'
import { SampleDialog } from './SampleDialog'

function AlphabetCard({
  label,
  index,
  accent = false,
  onSelect,
}: {
  label: string
  index: number
  accent?: boolean
  onSelect: (sample: HandSample) => void
}) {
  const hint = LABEL_HINTS[label]
  const isMark = Boolean(hint)
  const sample = HAND_SAMPLES[label]

  return (
    <button
      type="button"
      onClick={() => sample && onSelect(sample)}
      className={cn(
        'group w-full rounded-lg border p-3 text-left transition-colors duration-150 motion-reduce:transition-none hover:border-accent/60 hover:bg-surface-elevated focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-background active:translate-y-px disabled:cursor-not-allowed disabled:opacity-60 motion-reduce:transform-none',
        accent ? 'border-info/30 bg-surface' : 'border-border bg-surface',
      )}
      aria-label={`Xem mẫu ký hiệu ${label}`}
    >
      <div className="flex items-start justify-between gap-2">
        <span
          className={cn(
            'font-semibold leading-none tracking-[-0.045em] text-foreground',
            isMark ? 'text-sm leading-5' : 'text-3xl',
          )}
        >
          {label}
        </span>
        <Eye
          className="mt-0.5 size-3.5 shrink-0 text-muted transition-colors duration-150 motion-reduce:transition-none group-hover:text-foreground"
          aria-hidden="true"
        />
      </div>
      <div className="mt-3 flex items-end justify-between gap-2">
        {hint ? (
          <p
            className={cn(
              'flex items-start gap-1.5 text-xs leading-5',
              accent ? 'text-info' : 'text-muted',
            )}
          >
            <Info className="mt-0.5 size-3 shrink-0" aria-hidden="true" />
            {hint}
          </p>
        ) : (
          <p className="text-xs text-muted">Chữ cái VSL</p>
        )}
        <span className="shrink-0 font-mono text-xs tabular-nums text-muted">
          {String(index).padStart(2, '0')}
        </span>
      </div>
    </button>
  )
}

export function AlphabetSection() {
  const [selected, setSelected] = useState<HandSample | null>(null)

  return (
    <section
      id="alphabet"
      className="scroll-mt-20 border-t border-border pt-10 sm:pt-12"
    >
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted">
            <BookOpen className="size-3.5" aria-hidden="true" />
            Bảng ký hiệu
          </p>
          <h2 className="mt-2 text-2xl font-semibold text-foreground sm:text-3xl">
            25 lớp của model VSL
          </h2>
          <p className="mt-2 max-w-prose text-sm leading-6 text-muted">
            23 chữ cái trong bảng chữ cái tiếng Việt cùng 2 ký hiệu dấu thanh.
            Nhấn vào từng ký hiệu để xem mẫu bàn tay và làm theo.
          </p>
        </div>
        <span className="inline-flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1.5 text-xs tabular-nums text-muted">
          <Layers3 className="size-3.5" aria-hidden="true" />
          23 chữ cái + 2 dấu
        </span>
      </div>

      <p className="mt-4 inline-flex items-center gap-2 text-xs text-muted">
        <MousePointerClick className="size-3.5" aria-hidden="true" />
        Nhấn vào một ô để mở mẫu landmark của ký hiệu đó.
      </p>

      <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
        {ALPHABET.map((label, index) => (
          <AlphabetCard
            key={label}
            label={label}
            index={index + 1}
            onSelect={setSelected}
          />
        ))}
        {DIACRITICS.map((label, index) => (
          <AlphabetCard
            key={label}
            label={label}
            index={ALPHABET.length + index + 1}
            accent
            onSelect={setSelected}
          />
        ))}
      </div>

      <div className="mt-4 flex items-start gap-2 border-t border-border pt-3 text-xs leading-5 text-muted">
        <Info className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
        <p>
          Mẹo: giữ tay ổn định trong khung hình và tránh nền có nhiều bàn tay.
          Nếu kết quả nhảy giữa hai ký hiệu gần giống nhau, tăng “cửa sổ làm
          mượt” trong phần cài đặt.
        </p>
      </div>

      <SampleDialog sample={selected} onClose={() => setSelected(null)} />
    </section>
  )
}
